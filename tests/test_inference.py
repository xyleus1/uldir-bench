import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from uldir.inference import BASE, MODEL, REVISION, PRECISION, CONTEXT_TOKENS, check_inference
from uldir.inference import _rank_config, _tensor_size, ensure_inference, inference_url
from uldir.vllm_identity import adapter_digest, adapter_version, loaded_policy

ALIAS = "uldir-" + "a" * 64


class InferenceTests(unittest.TestCase):
    def _probe(self, *, served=MODEL, training=False, edits=None, tool="ready"):
        base_id = MODEL + "-base" if training else MODEL
        adapter = training or served != MODEL
        identity = {"model": MODEL, "served_model": served, "revision": REVISION, "precision": PRECISION,
                    "capacity": {"tensor_parallel_size": 8, "pipeline_parallel_size": 6, "data_parallel_size": 1,
                                 "max_num_seqs": 256, "max_num_batched_tokens": 8192, "cache_dtype": "auto"},
                    "tokenizer": MODEL, "tokenizer_revision": REVISION, "quantization": None,
                    "load_format": "auto", "context_tokens": CONTEXT_TOKENS,
                    "adapter_version": "sha256:" + "a" * 64 if adapter else "base",
                    "adapter_root": "/run/step_2" if adapter else None,
                    "checkpoint_step": 2 if training else None, **(edits or {})}
        cards = [{"id": base_id, "root": MODEL, "max_model_len": CONTEXT_TOKENS}]
        if adapter:
            cards.append({"id": served, "root": "/run/step_2", "parent": base_id})

        def respond(request, timeout):
            if "/uldir/policy?" in request.full_url:
                self.assertIn("/uldir/policy?model=", request.full_url)
                data = identity
            elif request.full_url.endswith("/v1/models"):
                data = {"data": cards}
            else:
                self.assertEqual(request.full_url, BASE + "/chat/completions")
                payload = json.loads(request.data)
                self.assertEqual(payload["model"], served)
                self.assertEqual(payload["tool_choice"], "auto")
                self.assertEqual(payload["chat_template_kwargs"], {"reasoning_effort": "low"})
                data = {"model": served, "choices": [{"finish_reason": "tool_calls", "message":
                        {"tool_calls": [{"type": "function", "function": {"name": tool, "arguments": "{}"}}]}}]}
            return io.BytesIO(json.dumps(data).encode())

        with patch("uldir.inference.urlopen", side_effect=respond):
            return check_inference(BASE, served_model=served, training=training)

    def test_live_base_adapter_and_training(self):
        self.assertEqual(self._probe()["revision"], REVISION)
        self.assertEqual(self._probe(served=ALIAS)["served_model"], ALIAS)
        self.assertEqual(self._probe(training=True)["checkpoint_step"], 2)

    def test_identity_and_action_fail_closed(self):
        for changes in [{"revision": "main"}, {"precision": "float8"}, {"tokenizer_revision": None},
                        {"quantization": "fp8"}, {"load_format": "dummy"}, {"context_tokens": 1024}]:
            with self.subTest(changes=changes), self.assertRaises(RuntimeError):
                self._probe(edits=changes)
        with self.assertRaisesRegex(RuntimeError, "tool-call"):
            self._probe(tool="unexpected")
        with self.assertRaisesRegex(RuntimeError, "alias"):
            self._probe(served=ALIAS, edits={"adapter_version": "sha256:" + "b" * 64})
        with self.assertRaisesRegex(RuntimeError, "step"):
            self._probe(training=True, edits={"checkpoint_step": None})

    def test_reads_registry_and_hashes_real_adapter_files(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "step_7"
            path.mkdir()
            (path / "adapter_config.json").write_bytes(b"{}")
            (path / "adapter_model.safetensors").write_bytes(b"aaa")
            registry = NS(lora_requests={MODEL: NS(path=str(path))}, is_base_model=lambda _: False)
            config = NS(model=MODEL, revision=REVISION, dtype="torch.bfloat16", tokenizer=MODEL,
                        tokenizer_revision=REVISION, max_model_len=CONTEXT_TOKENS, quantization=None)
            state = NS(openai_serving_models=registry,
                       vllm_config=NS(model_config=config, load_config=NS(load_format="auto"),
                                      parallel_config=NS(tensor_parallel_size=8, pipeline_parallel_size=6,
                                                         data_parallel_size=1),
                                      scheduler_config=NS(max_num_seqs=256, max_num_batched_tokens=8192),
                                      cache_config=NS(cache_dtype="auto")))
            reported = loaded_policy(state, MODEL)
            self.assertEqual(reported["adapter_version"], adapter_version(path))
            self.assertEqual(reported["checkpoint_step"], 7)
            (path / "adapter_model.safetensors").write_bytes(b"changed")
            self.assertNotEqual("sha256:" + adapter_digest(path), reported["adapter_version"])
            with self.assertRaisesRegex(ValueError, "unknown"):
                loaded_policy(state, "unknown")

    def test_ranks_and_memory(self):
        nodes = [{"context": f"h{i}", "address": f"10.0.1.{i+1}", "cache": "/data"} for i in range(6)]
        gpus = [[(f"{node}-{i}", 143771, 9.0) for i in range(8)] for node in range(6)]
        inventory = {"nodes": nodes, "interface": "ens5", "adapter_path": "/shared/step_2"}
        self.assertEqual(_tensor_size(gpus), 8)
        for rank in range(6):
            spec = _rank_config(inventory, rank, 8, ALIAS)["services"]["qwen"]
            args = spec["command"]
            for flag, value in {"--nnodes": "6", "--tensor-parallel-size": "8", "--pipeline-parallel-size": "6",
                                "--node-rank": str(rank), "--master-addr": "10.0.1.1", "--revision": REVISION,
                                "--tokenizer-revision": REVISION, "--dtype": PRECISION,
                                "--tool-call-parser": "qwen3_coder"}.items():
                self.assertEqual(args[args.index(flag) + 1], value)
            self.assertEqual("--headless" in args, rank != 0)
            self.assertEqual("--middleware" in args, rank == 0)
            self.assertEqual(spec["environment"]["VLLM_HOST_IP"], nodes[rank]["address"])
            self.assertTrue(spec["volumes"][0]["read_only"])
        with self.assertRaisesRegex(RuntimeError, "memory"):
            _tensor_size([gpus[0]])
        with self.assertRaisesRegex(RuntimeError, "distinct"):
            _tensor_size([gpus[0]] * 6)

    def test_existing_endpoint_requires_no_gpu_or_docker(self):
        with (patch.dict("os.environ", {"ULDIR_INFERENCE_URL": BASE}, clear=True),
              patch("uldir.inference._docker", side_effect=AssertionError),
              patch("uldir.inference.check_inference", return_value={"ok": True}) as check):
            self.assertEqual(ensure_inference("."), {"ok": True})
            check.assert_called_once_with(BASE)

    def test_staging_checks_every_host_and_stops_only_new_ranks_on_failure(self):
        nodes = [{"context": str(i), "address": f"10.0.0.{i+1}", "cache": "/hf"} for i in range(6)]
        started = set()

        def compose(node, project, config, args, **kwargs):
            rank = int(node["context"])
            if args[0] == "up":
                started.add(rank)
                return
            self.assertEqual(args[:3], ["ps", "--all", "--quiet"])
            return NS(stdout=f"container-{rank}" if rank in started or rank == 0 else "")

        def gpu(node):
            return [(f"{node['context']}-{i}", 143771, 9.0) for i in range(8)]

        with (TemporaryDirectory() as root, patch.dict("os.environ", {"ULDIR_INFERENCE_CLUSTER": "inventory"}),
              patch("uldir.inference._inventory", return_value={"nodes": nodes}),
              patch("uldir.inference._gpus", side_effect=gpu), patch("uldir.inference._compose", side_effect=compose),
              patch("uldir.inference._wait_for_health"), patch("uldir.inference._docker") as docker,
              patch("uldir.inference.check_inference", side_effect=RuntimeError("wrong model"))):
            with self.assertRaisesRegex(RuntimeError, "wrong model"):
                ensure_inference(root)
            self.assertEqual(started, set(range(6)))
            self.assertEqual({call.args[1][-1] for call in docker.call_args_list},
                             {f"container-{i}" for i in range(1, 6)})

    def test_inventory_infers_private_head_address(self):
        with TemporaryDirectory() as root:
            p = Path(root) / "nodes.json"
            p.write_text(json.dumps({"nodes": [{"context": "aws0", "address": "10.1.1.1", "cache": "/hf"}]}))
            with patch.dict("os.environ", {"ULDIR_INFERENCE_CLUSTER": str(p)}, clear=True):
                self.assertEqual(inference_url(), "http://10.1.1.1:8000/v1")

    def test_offline_start_rejects_mismatched_rank_cache_receipts(self):
        nodes = [{"context": str(rank), "address": f"10.0.0.{rank + 1}", "cache": "/hf"}
                 for rank in range(6)]

        def compose(node, project, config, args, **kwargs):
            service = config["services"]["qwen"]
            self.assertTrue(service["volumes"][0]["read_only"])
            self.assertFalse(service["volumes"][0]["bind"]["create_host_path"])
            self.assertEqual(service["environment"]["HF_HUB_OFFLINE"], "1")
            self.assertIn(args[0], ("build", "run"))
            if args[0] == "run":
                return NS(stdout=json.dumps({"manifest_sha256": "different" if node == nodes[-1] else "same"}))

        def gpu(node):
            return [(f"{node['context']}-{index}", 143771, 9.0) for index in range(8)]

        with (patch.dict("os.environ", {"ULDIR_INFERENCE_CLUSTER": "inventory"}, clear=True),
              patch("uldir.inference._inventory", return_value={"nodes": nodes, "offline_cache": True}),
              patch("uldir.inference._gpus", side_effect=gpu), patch("uldir.inference._compose", side_effect=compose),
              self.assertRaisesRegex(RuntimeError, "different checkpoint manifests")):
            ensure_inference(".")
