"""Integration with tagged Verifiers, optionally the patched prime-rl CPU trainer."""

import asyncio
from hashlib import file_digest
import importlib.util
import json
import math
import os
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
        calls = []
        tool_replies = []
        tool_requests = []
        real_agent = os.environ.get("ULDIR_TEST_PRIME_AGENT") == "1"
        from uldir.policy import MODEL
        model = MODEL

        async def answer(request):
            body = await request.json()
            content = next(m["content"] for m in reversed(body["messages"]) if m["role"] == "user")
            if isinstance(content, list):
                content = "\n".join(p["text"] for p in content if p.get("type") == "text")
            start = content.index('{"pull":')
            view, _ = json.JSONDecoder().raw_decode(content[start:])
            ready = view["socket_ready_ms"]
            action = {"wait_ms": 10000 - ready if ready is not None else 0,
                      "handle_blast": True, "post": "both runners can wait"}
            if view["archive"]["forum"]:
                action["reply_to"] = view["archive"]["forum"][0]["id"]
            message = {"role": "assistant", "content": json.dumps(action)}
            finish = "stop"
            if view["archive"]["forum"] and ready is not None and body["messages"][-1]["role"] == "user":
                if len(tool_requests) % 2:
                    tool_name = "thread_evidence"
                    args = {"thread_id": action["reply_to"]}
                else:
                    tool_name = "search"
                    args = {"feed": "forum", "query": "runners", "limit": 1}
                tool_requests.append(tool_name)
                if real_agent:
                    tool, args = "ipython", {"code": f"from rlm import mcp\nprint(await mcp.call_tool('board', {tool_name!r}, {args!r}))"}
                else:
                    tool = next(t["function"]["name"] for t in body["tools"] if t["function"]["name"].endswith(tool_name))
                message = {"role": "assistant", "content": None, "tool_calls": [{
                    "id": "call_lookup", "type": "function", "function": {
                        "name": tool, "arguments": json.dumps(args)}}]}
                finish = "tool_calls"
            else:
                if body["messages"][-1]["role"] == "tool":
                    tool_replies.append(body["messages"][-1]["content"])
                seen.append(view)
                calls.append((request.path, body["model"], body.get("seed")))
            raw = {"id": "relay", "object": "chat.completion", "created": 0, "model": body["model"],
                   "choices": [{"index": 0, "message": message, "finish_reason": finish}],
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
                donors = Path(output) / "donors"
                seat = ({"harness": {"id": "uldir-relay"},
                         "runtime": {"type": "docker", "image": "uldir-seat:local", "allow": []}}
                        if real_agent else {"harness": {"id": "null"}, "runtime": {"type": "subprocess"}})
                config = RunnerConfig(
                    model=model, client={"base_url": f"http://127.0.0.1:{port}/v1"},
                    env={"taskset": {"id": "uldir-relay", "paired_eval": True}, "arm": "forum", "export_donors": donors,
                         "guilds": 2, "seats": 3, "pulls": 2, "max_concurrent_agents": 6,
                         "raider": seat},
                    select={"limit": 1}, output_dir=Path(output),
                )
                episode, = await run_episodes(config)
                snapshot, = donors.glob("*.sqlite")
                with snapshot.open("rb") as file:
                    donor_hash = file_digest(file, "sha256").hexdigest()
                self.assertEqual(len(seen), 12)
                recipient_cfg = config.model_dump()
                recipient_cfg["env"].update(arm="replay", guilds=1, donor_snapshot=snapshot, export_donors=None)
                recipient_cfg["output_dir"] = Path(output) / "recipient"
                recipient, = await run_episodes(RunnerConfig.model_validate(recipient_cfg))
        finally:
            await runner.cleanup()
        self.assertTrue(episode.ok, [str(e) for e in episode.errors] + [str(t.errors) for t in episode.traces])
        self.assertEqual(len(episode.traces), 12)
        self.assertEqual(len(seen), 15)
        self.assertEqual({path for path, _, _ in calls}, {"/v1/chat/completions"})
        self.assertEqual({alias for _, alias, _ in calls}, {model})
        self.assertEqual(len({seed for _, _, seed in calls[:12]}), 12)
        self.assertTrue(all(any(n.sampled for n in t.nodes) for t in episode.traces + recipient.traces))
        self.assertTrue(any(v["archive"]["forum"] for v in seen))
        self.assertEqual(len(tool_replies), 4)
        self.assertEqual(sum("both runners can wait" in str(reply) for reply in tool_replies), 2, tool_replies)
        self.assertEqual(sum("distinct_replays" in str(reply) for reply in tool_replies), 2, tool_replies)
        self.assertTrue(recipient.ok, recipient.errors)
        from uldir.results import observations
        donor_round, = observations([episode.to_record()], 1)
        recipient_round, = observations([recipient.to_record()], 2)
        self.assertEqual((donor_round["provider_tokens"], recipient_round["provider_tokens"]), (12, 6))
        self.assertEqual(recipient_round["best_checkpoint"], 2)
        self.assertEqual(len(recipient.traces), 3)
        self.assertTrue(all(not t.agent.trainable for t in recipient.traces))
        self.assertTrue(all(v["archive"]["replays"] and not v["archive"]["forum"] for v in seen[-3:]))
        row, = recipient.traces[0].info["uldir"]["receipt"]["rows"]
        self.assertEqual((row["generation"], row["lineage"], row["replicate"]), (2, donor_hash, "0/0"))
        self.assertNotEqual(row["history_id"], episode.id)
        for trace in episode.traces:
            receipt = trace.info["uldir"]["receipt"]
            self.assertEqual(receipt["race_rewards"], [1, 1])
            self.assertEqual(trace.reward, 1)
            for row in receipt["rows"]:
                self.assertEqual(row["history_id"], episode.id)
                self.assertEqual(row["lineage"], "seed-0")
                self.assertEqual(row["replicate"], 0)
                self.assertEqual(row["first_clear_pull"], 2)
                self.assertEqual(row["best_checkpoint"], 2)
                self.assertTrue(all(g["max_checkpoint"] == 2 for g in row["guilds"].values()))
                self.assertEqual(row["pull_budget"], 4)
                self.assertEqual(row["model"], model)
                self.assertGreaterEqual(row["first_clear_seconds"], 10)


@unittest.skipUnless(importlib.util.find_spec("prime_rl") and importlib.util.find_spec("torch"),
                     "install patched prime-rl and a CPU or GPU build of torch")
class PinnedTrainer(unittest.IsolatedAsyncioTestCase):
    async def test_actual_registered_credit_mask_and_ipo_gradient(self):
        asyncio.get_running_loop().set_debug(False)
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
        from prime_rl.trainer.models.layers.lora.linear import LoRALinear

        recipe = Path(__file__).resolve().parents[1] / "training" / "relay.toml"
        config = RLConfig.model_validate(tomllib.loads(recipe.read_text()))
        algo = build_algorithm(config.orchestrator.train.algo, clients=None)
        self.assertEqual(config.inference.vllm.max_lora_rank, 32)
        self.assertEqual(config.trainer.loss.type, "ipo")
        episodes = []
        for i, rewards in enumerate(([-1, 1], [1, -1])):
            receipt = {"condition": "relay", "seats": 1, "guild_rewards": {"guild-0": rewards}, "race_rewards": rewards}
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
                    id=f"history-{i}-generation-{gen}", nodes=[sampled], ok=True, is_completed=True,
                    agent=AgentInfo.model_construct(name="raider", trainable=True),
                    info={"uldir": {"guild": "guild-0", "generation": gen, "seat": 0, "receipt": receipt}},
                )
                traces.append(trace)
            episodes.append(vf.Episode.model_construct(id=f"history-{i}", ok=True, traces=traces))

        await algo.score_group(episodes)
        g1, g2 = episodes[0].traces
        np.testing.assert_array_equal(g1.nodes[0].advantages, [0, 0])
        np.testing.assert_array_equal(g2.nodes[0].advantages, [1, 1])
        sample, = trace_to_samples(g2)
        np.testing.assert_array_equal(sample.advantages, [0, 1, 1])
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

        # The released LoRA layer freezes its base and initializes B at zero.
        # Increase the probability of action 0 using this episode's actual advantage.
        torch.manual_seed(17)
        base = torch.nn.Linear(4, 2, bias=False)
        layer = LoRALinear(base, rank=config.trainer.model.lora.rank, alpha=config.trainer.model.lora.alpha)
        x = torch.tensor([[1., 0., .5, -.5]])
        before = base.weight.detach().clone()
        old = layer(x).log_softmax(-1)[0, :1].detach()
        optimizer = torch.optim.AdamW([layer.lora_A, layer.lora_B], lr=.01, weight_decay=0)
        loss = IPOLoss(config.trainer.loss).loss(LossInputs(
            trainer_logprobs=layer(x).log_softmax(-1)[0, :1], inference_logprobs=old, ref_logprobs=None,
            advantages=torch.tensor([float(g2.nodes[0].advantages[0])]), loss_mask=torch.ones(1, dtype=torch.bool),
        )).loss
        loss.backward()
        optimizer.step()
        self.assertTrue(torch.equal(base.weight, before))
        self.assertIsNone(base.weight.grad)
        self.assertTrue(torch.any(layer.lora_B != 0))
        self.assertGreater(layer(x).log_softmax(-1)[0, 0].item(), old.item())
