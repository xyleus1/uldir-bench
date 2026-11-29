"""Integration with tagged Verifiers, optionally the patched prime-rl CPU trainer."""

import asyncio
import importlib.util
import json
import math
from pathlib import Path
import tempfile
import unittest


@unittest.skipUnless(importlib.util.find_spec("verifiers") and importlib.util.find_spec("uldir_relay"),
                     "install the native training environment to run the integration test")
class NativeRelay(unittest.IsolatedAsyncioTestCase):
    async def test_two_generations_through_verifiers(self):
        asyncio.get_running_loop().set_debug(False)
        from aiohttp import web
        from verifiers.v1.cli.run import run_episodes
        from verifiers.v1.configs.cli.run import RunnerConfig
        from verifiers.v1.dialects.chat import ChatDialect

        dialect = ChatDialect()
        seen = []

        async def answer(request):
            body = await request.json()
            view = json.loads(body["messages"][-1]["content"])
            seen.append(view)
            ready = view["socket_ready_ms"]
            action = {"wait_ms": 10000 - ready if ready is not None else 0,
                      "handle_blast": True, "post": "both runners can wait"}
            raw = {"id": "relay", "object": "chat.completion", "created": 0, "model": body["model"],
                   "choices": [{"index": 0, "message": {"role": "assistant", "content": json.dumps(action)},
                                "finish_reason": "stop"}],
                   "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}
            if not dialect.streaming(body):
                return web.json_response(raw)
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            for event in dialect.stream_events(raw):
                await response.write(event)
            await response.write_eof()
            return response

        app = web.Application()
        app.router.add_post("/{path:.*}", answer)
        runner = web.AppRunner(app)
        await runner.setup()
        try:
            site = web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            port = runner.addresses[0][1]
            with tempfile.TemporaryDirectory() as output:
                config = RunnerConfig(
                    model="local/relay", client={"base_url": f"http://127.0.0.1:{port}/v1"},
                    env={"taskset": {"id": "uldir-relay", "paired_eval": True}, "arm": "forum",
                         "guilds": 2, "seats": 3, "pulls": 2, "max_concurrent_agents": 6,
                         "raider": {"harness": {"id": "null"}, "runtime": {"type": "subprocess"}}},
                    select={"limit": 1}, output_dir=Path(output),
                )
                episode, = await run_episodes(config)
        finally:
            await runner.cleanup()
        self.assertTrue(episode.ok, [str(e) for e in episode.errors] + [str(t.errors) for t in episode.traces])
        self.assertEqual(len(episode.traces), 12)
        self.assertEqual(len(seen), 12)
        self.assertTrue(any(v["archive"]["forum"] for v in seen))
        for trace in episode.traces:
            receipt = trace.info["uldir"]["receipt"]
            self.assertEqual(receipt["race_rewards"], [1, 1])
            self.assertEqual(trace.reward, 1)
            for row in receipt["rows"]:
                self.assertEqual(row["history_id"], episode.id)
                self.assertEqual(row["lineage"], "seed-0")
                self.assertEqual(row["replicate"], 0)
                self.assertEqual(row["first_clear_pull"], 2)
                self.assertEqual(row["pull_budget"], 4)
                self.assertEqual(row["model"], "local/relay")


@unittest.skipUnless(importlib.util.find_spec("prime_rl") and importlib.util.find_spec("torch"),
                     "install patched prime-rl and a CPU or GPU build of torch")
class PinnedTrainer(unittest.IsolatedAsyncioTestCase):
    async def test_actual_registered_credit_mask_and_ipo_gradient(self):
        import numpy as np
        import tomllib
        import torch
        import verifiers.v1 as vf
        from verifiers.v1.trace import AgentInfo
        from verifiers.v1.types import AssistantMessage, WeightVersionSpan
        from prime_rl.configs.rl import RLConfig
        from prime_rl.orchestrator.algo import build_algorithm
        from prime_rl.orchestrator.train_sink import mask_stale_tokens
        from prime_rl.orchestrator.trajectories import trace_to_samples
        from prime_rl.trainer.rl.loss import IPOLoss, LossInputs

        recipe = Path(__file__).resolve().parents[1] / "training" / "relay.toml"
        config = RLConfig.model_validate(tomllib.loads(recipe.read_text()))
        algo = build_algorithm(config.orchestrator.train.algo, clients=None)
        self.assertEqual(config.inference.vllm.max_lora_rank, 32)
        self.assertEqual(config.trainer.loss.type, "ipo")
        episodes = []
        for i, rewards in enumerate(([-1, 1], [1, -1])):
            receipt = {"condition": "relay", "guild_rewards": {"guild-0": rewards}, "race_rewards": rewards}
            traces = []
            for gen in (1, 2):
                sampled = vf.MessageNode.model_construct(
                    parent=None, message=AssistantMessage(content="act"), sampled=True,
                    token_ids=np.array([1, 2, 3], dtype=np.int32), mask=np.array([False, True, True]),
                    logprobs=np.array([math.log(.6), math.log(.4)], dtype=np.float32),
                    weight_versions=[WeightVersionSpan(version="0", start=0, end=1),
                                     WeightVersionSpan(version="1", start=1, end=2)],
                )
                trace = vf.Trace.model_construct(
                    id=f"history-{i}-generation-{gen}", nodes=[sampled],
                    agent=AgentInfo.model_construct(name="raider", trainable=True),
                    info={"uldir": {"guild": "guild-0", "generation": gen, "receipt": receipt}},
                )
                traces.append(trace)
            episodes.append(vf.Episode.model_construct(id=f"history-{i}", ok=True, traces=traces))

        await algo.score_group(episodes)
        g1, g2 = episodes[0].traces
        np.testing.assert_array_equal(g1.nodes[0].advantages, [0, 0])
        np.testing.assert_array_equal(g2.nodes[0].advantages, [1, 1])
        sample, = trace_to_samples(g2)
        self.assertEqual(mask_stale_tokens(sample, g2.branches[0], fallback=1, min_version=1), 1)
        np.testing.assert_array_equal(sample.mask, [False, False, True])

        # Test an ordinary retained action, a large probability shift, and a context
        # token in the actual released trainer. Only the first receives a gradient.
        current = torch.log(torch.tensor([.5, .8, .3])).requires_grad_()
        old = torch.log(torch.tensor([.4, .2, .3]))
        result = IPOLoss(config.trainer.loss).loss(LossInputs(
            trainer_logprobs=current, inference_logprobs=old, ref_logprobs=None,
            advantages=torch.ones(3), loss_mask=torch.tensor([True, True, False]),
        ))
        result.loss.backward()
        torch.testing.assert_close(current.grad, torch.tensor([-1.25, 0., 0.]))
