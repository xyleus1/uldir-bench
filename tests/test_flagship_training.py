"""Fail closed on stale base weights and on single-GPU rollout replicas."""

import hashlib
import importlib.util
from pathlib import Path
import tempfile
import tomllib
import unittest

from training.cluster import cache_snapshot, source_dir, verify_blob
from uldir.policy import CONTEXT_TOKENS, MODEL, PRECISION, REVISION

ROOT = Path(__file__).resolve().parents[1]


class CheckpointTests(unittest.TestCase):
    def test_offline_driver_requires_matching_snapshot_ref(self):
        with tempfile.TemporaryDirectory() as temp:
            cache = Path(temp)
            ref = source_dir(cache) / "refs/main"
            ref.parent.mkdir(parents=True)
            ref.write_text("0" * 40)
            with self.assertRaisesRegex(ValueError, "dedicated HF cache"):
                cache_snapshot(cache)
            ref.write_text(REVISION)
            with self.assertRaises(FileNotFoundError):
                cache_snapshot(cache)

    def test_rejects_changed_blob_of_correct_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            blob = Path(tmp) / hashlib.sha256(b"abc").hexdigest()
            blob.write_bytes(b"abc")
            verify_blob(blob)
            blob.write_bytes(b"xyz")
            with self.assertRaisesRegex(ValueError, "content mismatch"):
                verify_blob(blob)

    def test_all_trainable_recipes_share_policy_and_parallelism(self):
        for filename in ("race", "relay"):
            with self.subTest(filename=filename):
                cfg = tomllib.loads((ROOT / "training" / f"{filename}.toml").read_text())
                trainer = cfg["trainer"]["model"]
                infer = cfg["inference"]["vllm"]
                layout = cfg["deployment"]
                self.assertEqual(cfg["model"]["name"], MODEL)
                self.assertEqual((infer["revision"], infer["tokenizer_revision"]), (REVISION, REVISION))
                self.assertEqual((trainer["optimization_dtype"], infer["dtype"]), (PRECISION, PRECISION))
                self.assertEqual(cfg["seq_len"], CONTEXT_TOKENS)
                self.assertEqual(cfg["orchestrator"]["renderer"]["name"], "qwen3.8")
                self.assertEqual(layout["num_train_nodes"] * layout["gpus_per_node"], 64)
                self.assertEqual(layout["num_infer_nodes"] * layout["gpus_per_node"],
                                 infer["tensor_parallel_size"] * infer["data_parallel_size"])
                self.assertTrue(infer["enable_expert_parallel"])
                self.assertEqual(trainer["lora"]["target_modules"], infer["lora_target_modules"])
                self.assertEqual(cfg["weight_broadcast"]["type"], "filesystem")


@unittest.skipUnless(importlib.util.find_spec("prime_rl") and importlib.util.find_spec("torch"),
                     "install the pinned trainer")
class NativeQwenTests(unittest.TestCase):
    def test_external_pool_uses_submitted_race_settings(self):
        from prime_rl.entrypoints.rl import write_subconfigs
        from training.launch import recipe_config
        from training.worker import worker_config

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cases = [
                ("test", {}, 2, 7200, 40),
                ("real", {}, 100, 7200, 2000),
                ("test", {"guild_count": 3, "time_cap_seconds": 1800}, 3, 1800, 60),
            ]
            for scale, options, guilds, cap, seats in cases:
                with self.subTest(scale=scale, options=options):
                    cfg = recipe_config(scale, dry_run=True, **options)
                    write_subconfigs(cfg, root)
                    orch, pool, actual = worker_config(root)
                    self.assertEqual((actual, pool.env.scale), (scale, scale))
                    self.assertEqual((pool.env.guild_count, pool.env.time_cap_seconds), (guilds, cap))
                    self.assertEqual(pool.env.difficulty, "mythic")
                    self.assertEqual(pool.serve.address, cfg.orchestrator.train.source[0].serve.address)
                    self.assertEqual(pool.serve.max_concurrent, 1)
                    source, = orch["train"]["source"]
                    self.assertEqual(source["group_size"], 2)
                    self.assertEqual(source["algo"], {"type": "uldir_race", "seats_per_race": seats})
                    self.assertEqual(orch["batch_size"], 2 * seats)
                    self.assertEqual(orch["model"]["name"], MODEL)
                    self.assertFalse((root / "envs/train/mythic-uldir.json").exists())
                    self.assertIn('"$INFER_URLS" "$ADMIN_URLS"', cfg.slurm.pre_run_command)

    def test_prime_adapts_attention_outputs_and_freezes_experts(self):
        import torch
        from prime_rl.trainer.lora import apply_lora_to_model, get_lora_state
        from prime_rl.trainer.models import get_custom_causal_lm_cls
        from prime_rl.trainer.models.qwen3_5.configuration_qwen3_5 import Qwen3_5MoeTextConfig
        from prime_rl.trainer.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer
        from training.launch import recipe_config

        recipe = recipe_config("test", dry_run=True)
        config = Qwen3_5MoeTextConfig(hidden_size=128, num_attention_heads=4, num_key_value_heads=2,
                                      head_dim=32, num_hidden_layers=1, layer_types=["full_attention"],
                                      num_experts=8, num_experts_per_tok=2, shared_expert_intermediate_size=64,
                                      moe_intermediate_size=64)
        config._attn_implementation = "flash_attention_3"
        self.assertEqual(get_custom_causal_lm_cls(config).__name__, "Qwen3_5ForCausalLM")
        with torch.device("meta"):
            layer = Qwen3_5DecoderLayer(config, 0)
            apply_lora_to_model(layer, recipe.trainer.model.lora)
        trainable = [name for name, weight in layer.named_parameters() if weight.requires_grad]
        self.assertEqual(len(trainable), 2)
        self.assertTrue(all(name.startswith("self_attn.o_proj.lora_") for name in trainable))
        self.assertTrue(all(key.startswith("self_attn.o_proj.lora_") for key in get_lora_state().adapter_state_dict()))
