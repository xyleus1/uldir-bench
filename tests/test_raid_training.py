"""Full-race policy interface and optimizer checks using controlled seat and realm I/O."""

import asyncio
from contextlib import asynccontextmanager
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from uldir.scoreboard import BOSSES, MARKER


@unittest.skipUnless(importlib.util.find_spec("verifiers") and importlib.util.find_spec("uldir_raid"),
                     "install the native training environment")
class RaidPolicyTests(unittest.IsolatedAsyncioTestCase):
    async def test_policy_provenance_rejects_stale_routes_and_unlabelled_tokens(self):
        import numpy as np
        import os
        from uldir.policy import CONTEXT_TOKENS, MODEL, PRECISION, REVISION
        from uldir_raid.policy_evidence import observe_policy, policy_receipt

        identity = dict(model=MODEL, served_model=MODEL, revision=REVISION, precision=PRECISION,
                        context_tokens=CONTEXT_TOKENS, tokenizer_revision=REVISION, checkpoint_step=7,
                        adapter_version="sha256:" + "b" * 64, capacity={"tensor_parallel_size": 8})
        ctx = SimpleNamespace(model=MODEL, client=SimpleNamespace(type="train", base_url="router/v1"))
        with patch.dict(os.environ, {"INFER_URLS": "router/v1", "ADMIN_URLS": "a/v1 b/v1"}):
            with patch("uldir.inference.check_inference", return_value=identity) as probe:
                opening = await observe_policy(ctx)
                self.assertEqual({c.args[0] for c in probe.call_args_list}, {"a/v1", "b/v1"})
            with patch("uldir.inference.check_inference", side_effect=[identity, {**identity, "checkpoint_step": 8}]):
                with self.assertRaisesRegex(ValueError, "disagree"):
                    await observe_policy(ctx)
        span = SimpleNamespace(start=0, end=2, version="7")
        node = SimpleNamespace(mask=np.ones(2, dtype=bool), weight_versions=[span], sampled=True)
        call = SimpleNamespace(node=0, model=MODEL, error=None)
        trace = SimpleNamespace(nodes=[node], id="0", info={"uldir_response_models": {MODEL: 1}},
                                calls=[call], agent=SimpleNamespace(config=ctx))
        roots = {("guild-0", 0): SimpleNamespace(trace=trace)}
        self.assertIsNotNone(policy_receipt(roots, 1, opening, opening)[0])
        call.node = len(trace.nodes)
        self.assertIsNone(policy_receipt(roots, 1, opening, opening)[0])
        call.node = 0
        self.assertIsNone(policy_receipt(roots, 2, opening, opening)[0])
        self.assertIsNone(policy_receipt(roots, 1, opening, {**opening, "checkpoint_step": 8})[0])
        node.weight_versions = [SimpleNamespace(start=1, end=2, version="7")]
        self.assertIsNone(policy_receipt(roots, 1, opening, opening)[0])
        node.weight_versions = [SimpleNamespace(start=0, end=1, version="7"),
                                SimpleNamespace(start=1, end=2, version="8")]
        self.assertIsNone(policy_receipt(roots, 1, opening, opening)[0])
        frozen = {**opening, "mode": "frozen", "checkpoint_step": None, "adapter_version": "base"}
        ctx.client.type = "eval"
        trace.info.clear()  # A requested model alone cannot attest the provider reply.
        self.assertIsNone(policy_receipt(roots, 1, frozen, frozen)[0])
        from verifiers.v1 import TaskData
        from verifiers.v1.utils.decorators import discover_decorated
        from uldir_raid.taskset import FrozenRaidTask

        hook, = discover_decorated(FrozenRaidTask(TaskData(name="mythic-uldir")), "intercept")
        hook(SimpleNamespace(model="wrong-route"), trace)
        self.assertIsNone(policy_receipt(roots, 1, frozen, frozen)[0])
        trace.info.clear()
        hook(SimpleNamespace(model=MODEL), trace)
        self.assertIsNotNone(policy_receipt(roots, 1, frozen, frozen)[0])

    async def test_next_decision_times_delivered_review_observations(self):
        from uldir.forum import RaceArchive
        from uldir_raid.players import GuildPlayers

        with TemporaryDirectory() as tmp, RaceArchive(Path(tmp) / "board", "forum") as board:
            def publish(guild):
                return board.finish_raid_pull(1, guild, 1, boss=BOSSES[0], instance=1,
                                              killed=False, checkpoint=0, events=[{"elapsed_ms": 0}])

            own, other = publish("guild-0"), publish("guild-1")
            thread = board.post(1, "guild-1", "Try a slower handoff", key="post", evidence=[other])
            commands = iter([
                (50, {"action": "replay", "replay_id": own}),
                (3, {"action": "replay", "replay_id": other, "guild": "guild-0"}),
                (9, {"action": "search", "feed": "forum", "query": "absent"}),
                (7, {"action": "search", "feed": "forum", "query": "handoff"}),
                (2, {"action": "evidence", "thread_id": thread}),
            ])
            clock, views, events = [100.], [], []
            pending = asyncio.Event()
            trace = SimpleNamespace(nodes=[], id="seat")
            crew = GuildPlayers("guild-0", None, [None], board, {}, events.append)
            crew.pull = 1
            crew.replay = own

            async def turn(payload):
                views.append(json.loads(payload))
                item = next(commands, None)
                if item is None:
                    clock[0] += 4
                    crew.cutoff = clock[0]
                    clock[0] += 1  # Delayed host handling of the terminal record.
                    crew.set_phase("holding")
                    clock[0] += 99  # Model transport drains after the clear.
                    pending.set()
                    await asyncio.Future()
                duration, action = item
                clock[0] += duration
                return SimpleNamespace(terminated=False, last_reply=json.dumps(action))

            with patch("uldir_raid.players.monotonic", side_effect=lambda: clock[0]):
                crew.set_phase("review")
                worker = asyncio.create_task(crew.serve(0, SimpleNamespace(turn=turn, trace=trace)))
                observing = asyncio.create_task(pending.wait())
                try:
                    async with asyncio.timeout(10):
                        done, _ = await asyncio.wait([worker, observing], return_when=asyncio.FIRST_COMPLETED)
                        if worker in done:
                            worker.result()
                finally:
                    worker.cancel()
                    observing.cancel()
                    await asyncio.gather(worker, observing, return_exceptions=True)
            observed = [e for e in events if e["event"] == "review_observation"]
            self.assertEqual([(e["source_kind"], e["source_ids"], e["source_action"], e["action_request"],
                               e["finished"] - e["decision_started"]) for e in observed],
                             [("own_replay", [own], "replay", 1, 3), ("other_replay", [other], "replay", 2, 9),
                              ("forum", [thread], "search", 4, 2), ("forum", [thread], "evidence", 5, 4)])
            self.assertEqual([e["source_guild"] for e in observed[:2]], ["guild-0", "guild-1"])
            self.assertEqual(views[1]["last_action_result"]["replay_id"], own)
            self.assertEqual(views[2]["last_action_result"]["replay_id"], other)
            self.assertEqual(views[3]["last_action_result"]["rows"], [])
            self.assertEqual(views[-1]["last_action_result"]["thread_id"], thread)

    async def test_phase_change_before_review_observation_submission(self):
        from uldir_raid.players import GuildPlayers

        events, views = [], []
        parked = asyncio.Event()
        page = {"events": [{"elapsed_ms": 12}], "guild": "guild-1", "replay_id": "clip", "start_ms": 0}
        board = SimpleNamespace(replay_clip=lambda *args, **kwargs: page)

        def log(event):
            events.append(event)
            if event["event"] == "seat_action":
                crew.set_phase("play")

        async def observe(seat):
            # A second phase change arrives before the payload reaches the model.
            crew.set_phase("holding")
            parked.set()
            return {}

        async def turn(payload):
            views.append(json.loads(payload))
            return SimpleNamespace(terminated=False, last_reply='{"action":"replay","replay_id":"clip"}')

        crew = GuildPlayers("guild-0", SimpleNamespace(observe=observe), [None], board, {}, log)
        crew.set_phase("review")
        interaction = SimpleNamespace(turn=turn, trace=SimpleNamespace(id="seat", nodes=[]))
        worker = asyncio.create_task(crew.serve(0, interaction))
        try:
            await asyncio.wait_for(parked.wait(), 5)
            self.assertEqual(len(views), 1)
            self.assertEqual([e["event"] for e in events], ["seat_action"])
        finally:
            worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)

    async def test_forty_persistent_seats_receive_the_same_native_reward(self):
        asyncio.get_running_loop().set_debug(False)
        import numpy as np
        import verifiers.v1 as vf
        from verifiers.v1.configs.cli.run import RunnerConfig
        from verifiers.v1.trace import AgentInfo, ModelCall
        from verifiers.v1.types import AssistantMessage, Usage, UserMessage, WeightVersionSpan
        from verifiers.v1.utils.loaders import load_environment
        from uldir.forum import RaceArchive
        from uldir.race import CompletedPull
        from uldir.race_report import race_report
        from uldir.policy import MODEL, PRECISION, REVISION, CONTEXT_TOKENS

        opening = dict(model=MODEL, served_model=MODEL, revision=REVISION, precision=PRECISION,
                       context_tokens=CONTEXT_TOKENS, tokenizer_revision=REVISION, checkpoint_step=0,
                       adapter_version="sha256:" + "b" * 64, mode="training", route="fixture", workers=["fixture"],
                       capacity=[{"tensor_parallel_size": 8}])
        wipe_ref, wipe_available = [], asyncio.Event()

        class Bridge:
            characters = tuple(f"character-{i}" for i in range(20))
            opening_snapshot = "a" * 64

            def __init__(self, name):
                self.name = name
                self.attempts = 0
                self.moved = [asyncio.Event() for _ in self.characters]

            async def wait_pull(self, observer):
                self.attempts += 1
                if self.name == "guild-1" and self.attempts > 1:
                    await asyncio.Future()
                await asyncio.gather(*(event.wait() for event in self.moved))
                if self.name == "guild-0":
                    await wipe_available.wait()
                await asyncio.sleep(.005)  # Allow cast confirmations to reach the guild.
                for event in self.moved:
                    event.clear()
                boss = BOSSES[self.attempts - 1]
                self.last_terminal_unix_ms = self.attempts * 100 + 1
                lines = tuple(MARKER + json.dumps({"v": 1, "map": 1861, "difficulty": 16, "instance": 4,
                                                   "boss": boss, "state": state, "unix_ms": self.attempts * 100 + i,
                                                   "tick_ms": self.attempts * 100 + i}) for i, state in
                              enumerate(("in_progress", "done" if self.name == "guild-0" else "fail")))
                for line in lines:
                    observer(line)
                return CompletedPull(lines, tuple({"elapsed_ms": 0, "character": c, "type": "spell_cast",
                                                   "data": {"source_guid": c, "spell_id": 123}}
                                                  for c in self.characters))

            def audit(self, cutoff, guild):
                if cutoff != 801 or guild["pulls_completed"] != (8 if self.name == "guild-0" else 1):
                    raise ValueError("unexpected final realm state")

            async def observe(self, seat):
                return {"character": self.characters[seat], "state": {"guid": self.characters[seat]}}

            async def act(self, seat, lua):
                self.moved[seat].set()
                return {"result": {"confirmed": True, "event": {"type": "spell_cast", "t": self.attempts * 100,
                                    "data": {"source_guid": self.characters[seat], "spell_id": 123}}}}

        class Agent:
            def __init__(self):
                self.traces = []
                self.ctx = SimpleNamespace(sampling=SimpleNamespace(model_dump=lambda **kw: {}))

            @asynccontextmanager
            async def interaction(self, player):
                trace = vf.Trace.model_construct(
                    id=str(len(self.traces)), nodes=[], ok=True,
                    agent=AgentInfo.model_construct(name="raider", trainable=True,
                          config=SimpleNamespace(client=SimpleNamespace(type="train", base_url="fixture"))))
                self.traces.append(trace)
                usage = Usage(prompt_tokens=5, cached_input_tokens=3, completion_tokens=2)
                reviewed = set()
                watches = player.data.system_prompt.startswith("Guild guild-0, seat 0,")
                other_guild = player.data.system_prompt.startswith("Guild guild-1,")

                async def turn(payload):
                    view = json.loads(payload)
                    if other_guild and view["pull"] > 1:
                        await asyncio.Future()
                    await asyncio.sleep(.001)
                    if view["phase"] == "play":
                        action = {"action": "lua", "code": "return spells.cast(123)"}
                    elif watches and view["pull"] == 1 and view["pull"] not in reviewed:
                        reviewed.add(view["pull"])
                        action = {"action": "replay", "replay_id": wipe_ref[0]}
                    else:
                        action = {"action": "ready"}
                    text = json.dumps(action)
                    parent = len(trace.nodes)
                    trace.nodes.append(vf.MessageNode.model_construct(message=UserMessage(content=payload),
                                       token_ids=np.array([10]), mask=np.array([False])))
                    trace.calls.append(ModelCall(model=MODEL, node=len(trace.nodes), usage=usage))
                    trace.nodes.append(vf.MessageNode.model_construct(
                        parent=parent, message=AssistantMessage(content=text), sampled=True, token_ids=np.array([11, 12]),
                        mask=np.array([False, True]), logprobs=np.array([-1.]),
                        weight_versions=[WeightVersionSpan(version="0", start=0, end=1)]))
                    return SimpleNamespace(terminated=False, last_reply=text)

                yield SimpleNamespace(trace=trace, turn=turn)

        env = load_environment(RunnerConfig(env={"taskset": {"id": "uldir-raid"}}).env)
        self.assertEqual(env.config.scale, "test")
        self.assertIsNone(env.config.max_concurrent_agents)
        self.assertIsNone(env.config.timeout.episode)
        agent = Agent()
        bridges = {name: Bridge(name) for name in ("guild-0", "guild-1")}
        with TemporaryDirectory() as root:
            folder = Path(root)
            with RaceArchive(folder / "board", "forum") as board, patch("uldir_raid.env.observe_policy", return_value=opening):
                events = []
                def log(event):
                    events.append(event)
                    if event["event"] == "replay_published" and event["guild"] == "guild-1":
                        wipe_ref.append(event["replay_id"])
                        wipe_available.set()

                await asyncio.wait_for(env._run_players(next(iter(env.taskset)), SimpleNamespace(raider=agent),
                                                        bridges, board, {}, log, folder, "test", opening), 45)
                result = json.loads((folder / "result.json").read_text())
                (folder / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
                self.assertTrue(race_report(folder)["pilot"]["passed"])
                sample = json.loads((folder / "raid-action.json").read_text())
                self.assertEqual((sample["prompt_token_ids"], sample["action_token_ids"]), ([10, 11], [12]))
                self.assertEqual(json.loads(sample["messages"][0]["content"])["player"]["character"],
                                 sample["cast"]["character"])
        self.assertEqual((result["status"], result["winner"]), ("cleared", "guild-0"))
        self.assertEqual(len(result["traces"]), 40)
        self.assertEqual(result["opening_snapshot"], "a" * 64)
        self.assertEqual(result["models"], [MODEL])
        self.assertEqual(result["policy"]["adapter_version"], opening["adapter_version"])
        calls = sum(len(t.calls) for t in agent.traces)
        self.assertEqual(result["usage"], {"model_calls": calls, "calls_with_usage": calls,
                                          "calls_with_cache_usage": calls, "input_tokens": 8 * calls,
                                          "cached_input_tokens": 3 * calls, "completion_tokens": 2 * calls})
        self.assertTrue(all(t.reward == result["reward"] for t in agent.traces))
        self.assertTrue(result["training_roster_complete"])
        self.assertEqual(result["reward"], -result["elapsed_seconds"] / 3600)
        reviewed = [e for e in events if e["event"] == "seat_action" and e["action"] == "replay"]
        self.assertTrue(reviewed)
        self.assertTrue(all("action_error" not in e and e["end_node"] > e["first_node"] for e in reviewed))

    @unittest.skipUnless(importlib.util.find_spec("prime_rl") and importlib.util.find_spec("torch"),
                         "install the pinned trainer extras")
    async def test_prime_grpo_keeps_on_time_review_tokens(self):
        import numpy as np
        import tomllib
        import verifiers.v1 as vf
        from verifiers.v1.trace import AgentInfo
        from verifiers.v1.types import AssistantMessage
        from prime_rl.configs.rl import RLConfig
        from prime_rl.orchestrator.algo import build_algorithm
        from prime_rl.orchestrator.trajectories import trace_to_samples
        from uldir_raid.env import mask_unapplied

        recipe = Path(__file__).resolve().parents[1] / "training" / "race.toml"
        config = RLConfig.model_validate(tomllib.loads(recipe.read_text()))
        serve = config.orchestrator.train.source[0].serve
        self.assertEqual((serve.pool.type, serve.pool.num_workers, serve.max_concurrent), ("static", 1, 1))
        self.assertEqual(config.orchestrator.concurrency.max_inflight, 2)
        algo = build_algorithm(config.orchestrator.train.algo, clients=None)
        episodes = []
        for i, reward in enumerate((-1., -3.)):
            traces = []
            for seat in range(40):
                nodes = [vf.MessageNode.model_construct(
                    parent=0 if j == 1 else None, message=AssistantMessage(content="act"), sampled=True,
                    token_ids=np.array([1, 2], dtype=np.int32), mask=np.array([False, True]),
                    logprobs=np.array([-1.], dtype=np.float32)) for j in range(3)]
                trace = vf.Trace.model_construct(id=f"{i}/{seat}", nodes=nodes, ok=True, is_completed=True,
                                                 agent=AgentInfo.model_construct(name="raider", trainable=True))
                trace.record_reward("time_to_first_clear_hours", reward)
                mask_unapplied(trace, {0})
                traces.append(trace)
            episodes.append(vf.Episode.model_construct(id=f"race-{i}", ok=True, traces=traces))
        await algo.score_group(episodes)
        for i, episode in enumerate(episodes):
            for trace in episode.traces:
                self.assertEqual(trace.nodes[0].advantages.tolist(), [1. if i == 0 else -1.])
                sample, = trace_to_samples(trace)
                self.assertEqual(list(sample.mask), [False, True, False, False])
                self.assertEqual(list(sample.logprobs), [0., -1., 0., 0.])
                self.assertEqual([n["node"] for n in trace.info["uldir_unapplied"]], [1, 2])
