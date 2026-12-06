import io
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import tempfile
import tomllib
import unittest
from unittest.mock import patch

from uldir.policy import MODEL, PRECISION, REVISION
from uldir.qualify import _broadcast, _effect, _score, paired_reports, qualify


class PolicyQualificationTests(unittest.TestCase):
    def test_native_recipes_use_one_checkpoint(self):
        root = Path(__file__).resolve().parents[1]
        for path in ("configs/uldir/race.toml", "configs/uldir/pilot.toml", "environments/uldir/pilot.toml"):
            with (root / path).open("rb") as f:
                self.assertEqual(tomllib.load(f)["model"], MODEL)
        for path in ("training/race.toml", "training/relay.toml"):
            with (root / path).open("rb") as f:
                job = tomllib.load(f)
            self.assertEqual(job["model"]["name"], MODEL)
            self.assertEqual(job["inference"]["vllm"]["revision"], REVISION)

    def test_scores_exact_observed_action_ids(self):
        body = {"model": MODEL, "choices": [{"prompt_token_ids": [0, 50, 90], "prompt_logprobs":
                [None, {"50": {"logprob": -3}}, {"2": {"logprob": -0.1}, "90": {"logprob": -4.2}}]}]}

        def send(req, timeout):
            self.assertEqual(req.full_url, "http://local/v1/completions")
            self.assertEqual(req.get_method(), "POST")
            self.assertEqual(req.get_header("Authorization"), "Bearer test-token")
            self.assertEqual(timeout, 300)
            data = json.loads(req.data)
            self.assertEqual(data["prompt"], [0, 50, 90])
            self.assertFalse(data["add_special_tokens"])
            self.assertTrue(data["return_token_ids"])
            return io.BytesIO(json.dumps(body).encode())
        with (patch.dict("os.environ", {"ULDIR_INFERENCE_API_KEY": "test-token"}),
              patch("uldir.inference.urlopen", send)):
            self.assertEqual(_score("http://local/v1", MODEL, [0, 50], [90]), [-4.2])
            body["choices"][0]["prompt_token_ids"] = [1, 50, 90]
            with self.assertRaisesRegex(ValueError, "exact saved"):
                _score("http://local/v1", MODEL, [0, 50], [90])

    def test_unchanged_and_noisy_scores_do_not_qualify(self):
        with self.assertRaisesRegex(ValueError, "repeat variation"):
            _effect([[-2], [-1.9]], [[-1.95], [-1.89]])
        with self.assertRaises(ValueError):
            _effect([[-1], [-1]], [[-1], [-1]])

    @unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("safetensors"),
                         "requires the training environment")
    def test_reads_committed_pytorch_optimizer_checkpoint_and_peft_export(self):
        import torch
        import torch.distributed.checkpoint as dcp
        from safetensors.torch import save_file
        from uldir.vllm_identity import adapter_version
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            lora = torch.nn.Parameter(torch.zeros((2, 2)))
            optim = torch.optim.AdamW([lora])
            (lora.sum() - 1).square().backward()
            optim.step()
            ckpt = root / "checkpoints/step_1/trainer"
            dcp.save({"app": {"optimizers": optim.state_dict(), "progress": {"step": 1}}}, checkpoint_id=ckpt)
            exported = root / "broadcasts/step_1"
            exported.mkdir(parents=True)
            save_file({"lora_B.weight": lora.detach()}, str(exported / "adapter_model.safetensors"))
            (exported / "adapter_config.json").write_text('{"r": 2}')
            initial = root / "broadcasts/step_0"
            initial.mkdir()
            (initial / ".finished").touch()
            save_file({"lora_B.weight": torch.zeros_like(lora)}, str(initial / "adapter_model.safetensors"))
            with self.assertRaisesRegex(ValueError, "committed"):
                _broadcast(root, 1)
            (exported / ".finished").touch()
            self.assertEqual(_broadcast(root, 1), adapter_version(exported))
            save_file({"lora_B.weight": lora.detach()}, str(initial / "adapter_model.safetensors"))
            with self.assertRaisesRegex(ValueError, "identical adapter"):
                _broadcast(root, 1)

    def test_training_receipt_binds_broadcast_to_action_and_served_adapter(self):
        digest = "sha256:" + "2" * 64
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            policy = dict(model=MODEL, revision=REVISION, precision=PRECISION, adapter_version=digest,
                          checkpoint_step=1, mode="training", served_model=MODEL)
            receipt = dict(race_id="race-1", policy=policy, action_sample="raid-action.json", traces={"guild-0/0": "t1"})
            sample = dict(race_id="race-1", **policy, prompt_token_ids=[0, 999], action_token_ids=[32], guild="guild-0",
                          seat=0, trace="t1", replay_id="r1", cast={"spell_id": 123}, action={"action": "lua"})
            (root / "raid-action.json").write_text(json.dumps(sample))
            receipt["action_sample_sha256"] = sha256((root / "raid-action.json").read_bytes()).hexdigest()
            (root / "result.json").write_text(json.dumps(receipt))
            def identity(url, served_model, exercise_tool):
                return dict(served_model=served_model, adapter_version="base" if served_model == MODEL else digest)
            with (patch("uldir.qualify._broadcast", return_value=digest),
                  patch("uldir.inference.inference_url", return_value="http://local/v1"),
                  patch("uldir.inference.check_inference", identity),
                  patch("uldir.qualify._score", side_effect=[[-2.0], [-1.9], [-1.90], [-2.0]]) as score):
                result = qualify(root, 1, root)
                self.assertGreater(result["largest_gap_above_repeat_variation"], 0.09)
                self.assertEqual(result["action_tokens"], 1)
                self.assertEqual(score.call_count, 4)
                with self.assertRaisesRegex(ValueError, "rollout weights"):
                    qualify(root, 2, root)

    def test_mismatched_opening_state_rejected_in_paired_report(self):
        with tempfile.TemporaryDirectory() as directory:
            dirs = [Path(directory) / name for name in ("a", "b")]
            for d in dirs:
                d.mkdir()
                (d / "result.json").write_text(json.dumps(dict(race_id=d.name, scale="test", opening_snapshot=d.name)))
            with self.assertRaisesRegex(ValueError, "opening_snapshot"):
                paired_reports(dirs)

    def test_pair_keeps_unfinished_races_and_matches_controls(self):
        with tempfile.TemporaryDirectory() as directory:
            dirs = [Path(directory) / name for name in ("initial", "updated")]
            digest = "8" * 64
            before = dict(scale="test", controls={"guild_count": 2, "serving_capacity": [{"max_num_seqs": 256}],
                                                  "reward_version": "boss-progress-overtime-v1"},
                          references={"manual": "abc"}, opening_snapshot="same", status="censored", race_id="one",
                          policy=dict(model=MODEL, served_model=MODEL, revision=REVISION, precision=PRECISION,
                                      adapter_version="base", mode="frozen"))
            after = dict(before, race_id="two", policy=dict(before["policy"], served_model="uldir-" + digest,
                                                            adapter_version="sha256:" + digest))
            for folder, receipt in zip(dirs, (before, after), strict=True):
                folder.mkdir()
                (folder / "result.json").write_text(json.dumps(receipt))
            result = paired_reports(dirs)
            self.assertEqual(result["base"]["status"], "censored")
            self.assertIsNone(result["adapter"]["reward"])
            for key, value in (("serving_capacity", [{"max_num_seqs": 128}]), ("reward_version", "elapsed-hours")):
                with self.subTest(key=key):
                    after["controls"] = {**before["controls"], key: value}
                    (dirs[1] / "result.json").write_text(json.dumps(after))
                    with self.assertRaisesRegex(ValueError, "controls"):
                        paired_reports(dirs)
