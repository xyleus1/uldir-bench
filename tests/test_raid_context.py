import importlib.util
import json
from pathlib import Path
import tomllib
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from uldir.policy import MODEL


@unittest.skipUnless(importlib.util.find_spec("uldir_raid") and importlib.util.find_spec("verifiers"),
                     "install the native raid environment")
class RaidContextTests(unittest.IsolatedAsyncioTestCase):
    async def test_serving_training_and_native_compaction_share_a_window(self):
        from uldir_raid.harness import RaidHarness
        from verifiers.v1.harnesses.prime_agent.harness import PrimeAgentHarness, PrimeAgentHarnessConfig
        from verifiers.v1.utils.loaders import harness_class

        self.assertIs(harness_class("uldir-raid"), RaidHarness)
        config = SimpleNamespace(command=["--provider", "old", "--model", "old"])
        runtime = SimpleNamespace(write=AsyncMock())
        harness = RaidHarness(PrimeAgentHarnessConfig(id="uldir-raid"))
        with patch.object(PrimeAgentHarness, "prepare_acp", AsyncMock(return_value=config)):
            await harness.prepare_acp(SimpleNamespace(model=MODEL), SimpleNamespace(id="seat"),
                                      runtime, "http://endpoint/v1", "", [], None)
        settings = {p.rsplit("/", 1)[-1]: json.loads(data) for (p, data), _ in runtime.write.call_args_list}
        model, = settings["models.json"]["providers"]["uldir"]["models"]
        recipe = tomllib.loads((Path(__file__).resolve().parents[1] / "training/race.toml").read_text())
        self.assertEqual(recipe["seq_len"], model["contextWindow"])
        self.assertEqual(recipe["inference"]["vllm"]["max_model_len"], model["contextWindow"])
        self.assertEqual(recipe["orchestrator"]["train"]["sampling"]["max_completion_tokens"], model["maxTokens"])
        settings = settings["settings.json"]["compaction"]
        self.assertTrue(settings["enabled"])
        # Prime Agent v0.10.6-beta.55 reserves at least 4096 tokens before compacting.
        threshold = model["contextWindow"] - model["maxTokens"] - max(4096, settings["reserveTokens"])
        self.assertGreater(threshold, settings["keepRecentTokens"] + 2 * settings["reserveTokens"])

    def test_late_action_is_retained_after_a_context_fork(self):
        import numpy as np
        import verifiers.v1 as vf
        from verifiers.v1.trace import AgentInfo
        from verifiers.v1.types import AssistantMessage, UserMessage
        from uldir_raid.harness import CONTEXT_TOKENS, samples_fit_context

        def node(parent, size, sampled):
            mask = np.zeros(size, dtype=bool)
            mask[-1] = sampled
            return vf.MessageNode.model_construct(parent=parent, token_ids=np.ones(size, dtype=np.int32),
                                                  mask=mask, sampled=sampled,
                                                  logprobs=np.full(int(sampled), -1., dtype=np.float32),
                                                  message=(AssistantMessage(content="act") if sampled else
                                                           UserMessage(content="player view")))

        # The native trace retains both physical model contexts after a player session compacts.
        nodes = [node(None, CONTEXT_TOKENS - 1, False), node(0, 1, True),
                 node(None, 512, False), node(2, 1, True)]
        trace = vf.Trace.model_construct(id="seat", nodes=nodes, ok=True, is_completed=True,
                                         agent=AgentInfo.model_construct(name="raider", trainable=True))
        self.assertTrue(samples_fit_context(trace, {1, 3}))
        self.assertEqual(sum(branch.sampled_mask[:CONTEXT_TOKENS].sum() for branch in trace.branches), 2)
        nodes.append(node(1, 1, True))
        self.assertFalse(samples_fit_context(trace, {1, 3, 4}))
        self.assertTrue(samples_fit_context(trace, {1, 3}))
