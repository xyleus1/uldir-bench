"""Full-race policy interface and optimizer checks using controlled seat and realm I/O."""

import asyncio
from contextlib import asynccontextmanager, nullcontext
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

    async def _run_shared_reward_race(self, ending):
        loop = asyncio.get_running_loop()
        loop.set_debug(False)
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
        from uldir_raid.policy_evidence import save_action

        opening = dict(model=MODEL, served_model=MODEL, revision=REVISION, precision=PRECISION,
                       context_tokens=CONTEXT_TOKENS, tokenizer_revision=REVISION, checkpoint_step=0,
                       adapter_version="sha256:" + "b" * 64, mode="training", route="fixture", workers=["fixture"],
                       capacity=[{"tensor_parallel_size": 8}])
        wipe_ref, wipe_available = [], asyncio.Event()
        rewards_before_replay = []
        first_kill_replay = asyncio.Event()

        class FixtureFailure(RuntimeError):
            pass

        class Bridge:
            characters = tuple(f"character-{i}" for i in range(20))
            opening_snapshot = "a" * 64

            def __init__(self, name):
                self.name = name
                self.attempts = 0
                self.moved = [asyncio.Event() for _ in self.characters]

            async def prepare(self):
                pass

            async def wait_pull(self, observer):
                self.attempts += 1
                if self.attempts > 1 and (self.name == "guild-1" or ending == "time_cap"):
                    await asyncio.Future()
                await asyncio.gather(*(event.wait() for event in self.moved))
                if self.name == "guild-0":
                    await wipe_available.wait()
                await asyncio.sleep(.005)  # Allow cast confirmations to reach the guild.
                for event in self.moved:
                    event.clear()
                boss = BOSSES[self.attempts - 1]
                won = self.name == "guild-0"
                start_ms = 500_000 + self.attempts * 100 if won else 100
                self.last_terminal_unix_ms = start_ms + (1 if won else 475_000)
                transitions = (("in_progress", start_ms), ("done" if won else "fail", self.last_terminal_unix_ms))
                lines = tuple(MARKER + json.dumps({"v": 1, "map": 1861, "difficulty": 16, "instance": 4,
                                                   "boss": boss, "state": state, "unix_ms": stamp,
                                                   "tick_ms": stamp}) for state, stamp in transitions)
                for line in lines:
                    observer(line)
                rewards_before_replay.append(tuple(trace.reward for trace in agent.traces))
                if ending == "replay_failure" and self.name == "guild-0":
                    raise FixtureFailure("replay collection failed")
                return CompletedPull(lines, tuple({"elapsed_ms": 0, "character": c, "type": "spell_cast",
                                                   "data": {"source_guid": c, "spell_id": 123}}
                                                  for c in self.characters))

            def audit(self, cutoff, guild):
                expected = (8, 0) if self.name == "guild-0" else (1, 60_000)
                if cutoff != 500_801 or (guild["pulls_completed"], guild["overtime_ms"]) != expected:
                    raise ValueError("unexpected final realm state")
                if ending == "audit_failure" and self.name == "guild-0":
                    raise FixtureFailure("realm audit failed")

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

        env_config = {"taskset": {"id": "uldir-raid"}}
        if ending == "time_cap":
            env_config.update(time_cap_seconds=3, arm="private")
        env = load_environment(RunnerConfig(env=env_config).env)
        self.assertEqual(env.config.scale, "test")
        self.assertIsNone(env.config.max_concurrent_agents)
        self.assertIsNone(env.config.timeout.episode)
        agent = Agent()
        bridges = {name: Bridge(name) for name in ("guild-0", "guild-1")}
        finish_pull = RaceArchive.finish_raid_pull

        def publish(archive, generation, guild, pull, **encounter):
            replay = finish_pull(archive, generation, guild, pull, **encounter)
            if guild == "guild-1":
                loop.call_soon_threadsafe(wipe_ref.append, replay)
                loop.call_soon_threadsafe(wipe_available.set)
            else:
                loop.call_soon_threadsafe(first_kill_replay.set)
            return replay

        artifact_error = FixtureFailure("could not save action evidence") if ending == "artifact_failure" else None
        with (TemporaryDirectory() as root,
              patch.dict("os.environ", {"ULDIR_RUNS": root, "ULDIR_REALMS": "fixture", "ULDIR_MANUALS": ""}),
              patch("uldir.realm_bridge.lease_realms", return_value=nullcontext(bridges)),
              patch("uldir_raid.env.observe_policy", return_value=opening),
              patch("uldir_raid.env.save_action", wraps=save_action, side_effect=artifact_error),
              patch.object(RaceArchive, "finish_raid_pull", publish)):
            race = env.run(next(iter(env.taskset)), SimpleNamespace(raider=agent))
            if ending == "operator_stop":
                running = asyncio.create_task(race)
                try:
                    await asyncio.wait_for(first_kill_replay.wait(), 10)
                finally:
                    running.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await asyncio.wait_for(running, 10)
            elif ending not in ("cleared", "time_cap"):
                try:
                    await asyncio.wait_for(race, 45)
                except* FixtureFailure:
                    pass
                else:
                    self.fail(f"race survived {ending}")
            else:
                await asyncio.wait_for(race, 45)
            folder, = Path(root).iterdir()
            result = json.loads((folder / "result.json").read_text(encoding="utf-8"))
            events = [json.loads(line) for line in (folder / "events.jsonl").read_text(encoding="utf-8").splitlines()]
            report = race_report(folder)
            sample_path = folder / "raid-action.json"
            sample = json.loads(sample_path.read_text(encoding="utf-8")) if sample_path.exists() else None
        return result, report, sample, events, agent.traces, rewards_before_replay

    def _assert_encounter_rewards(self, events, rewards_before_replay):
        encounters = [event for event in events if event["event"] == "pull_finished"]
        self.assertTrue(encounters)
        self.assertEqual(len(encounters), len(rewards_before_replay))
        previous_reward = 0.0
        for i, (event, seat_rewards) in enumerate(zip(encounters, rewards_before_replay, strict=True)):
            expected = i - 60 / 7200
            self.assertAlmostEqual(event["reward_delta"], expected - previous_reward, places=12)
            self.assertAlmostEqual(event["cumulative_reward"], expected, places=12)
            self.assertEqual(event["boss_points"], int(i > 0))
            self.assertEqual(event["overtime_seconds"], 0 if i else 60)
            self.assertEqual(seat_rewards, (event["cumulative_reward"],) * 40)
            previous_reward = expected
        return encounters

    async def test_forty_persistent_seats_receive_the_same_native_reward(self):
        from uldir.policy import MODEL

        result, report, sample, events, traces, rewards_before_replay = await self._run_shared_reward_race("cleared")
        encounters = self._assert_encounter_rewards(events, rewards_before_replay)
        self.assertEqual([event["killed"] for event in encounters], [False] + [True] * 8)
        self.assertAlmostEqual(sum(event["reward_delta"] for event in encounters), result["reward"], places=12)
        self.assertTrue(report["pilot"]["passed"])
        self.assertEqual((sample["prompt_token_ids"], sample["action_token_ids"]), ([10, 11], [12]))
        self.assertEqual(json.loads(sample["messages"][0]["content"])["player"]["character"],
                         sample["cast"]["character"])
        self.assertEqual((result["status"], result["winner"]), ("cleared", "guild-0"))
        self.assertEqual(len(result["traces"]), 40)
        self.assertEqual(result["opening_snapshot"], "a" * 64)
        self.assertEqual(result["models"], [MODEL])
        self.assertEqual(result["policy"]["adapter_version"], "sha256:" + "b" * 64)
        self.assertEqual(result["controls"]["reward_version"], "boss-progress-overtime-v1")
        for trace in traces:
            identity = trace.info["uldir_race"]
            self.assertEqual((identity["status"], identity["checkpoint_step"], identity["adapter_version"]),
                             ("cleared", 0, result["policy"]["adapter_version"]))
        calls = sum(len(t.calls) for t in traces)
        self.assertEqual(result["usage"], {"model_calls": calls, "calls_with_usage": calls,
                                          "calls_with_cache_usage": calls, "input_tokens": 8 * calls,
                                          "cached_input_tokens": 3 * calls, "completion_tokens": 2 * calls})
        self.assertEqual([t.reward for t in traces], [result["reward"]] * 40)
        self.assertTrue(result["training_roster_complete"])
        self.assertAlmostEqual(result["reward"], 8 - 60 / 7200, places=12)
        reviewed = [e for e in events if e["event"] == "seat_action" and e["action"] == "replay"]
        self.assertTrue(reviewed)
        self.assertTrue(all("action_error" not in e and e["end_node"] > e["first_node"] for e in reviewed))

    async def test_invalid_races_discard_provisional_encounter_rewards(self):
        for ending, reason in (("operator_stop", "operator_stop"), ("replay_failure", "infrastructure"),
                               ("audit_failure", "infrastructure"), ("artifact_failure", "infrastructure")):
            with self.subTest(ending=ending):
                result, _, _, events, traces, rewards_before_replay = await self._run_shared_reward_race(ending)
                encounters = self._assert_encounter_rewards(events, rewards_before_replay)
                self.assertTrue(any(event["killed"] for event in encounters))
                self.assertGreater(encounters[-1]["cumulative_reward"], 0)
                self.assertEqual((result["status"], result["reason"], result["reward"]), ("censored", reason, None))
                self.assertEqual([(trace.is_dropped, trace.rewards) for trace in traces], [(True, {})] * 40)

    async def test_time_cap_keeps_diagnostics_and_discards_provisional_training_rewards(self):
        result, report, _, events, traces, rewards_before_replay = await self._run_shared_reward_race("time_cap")
        self._assert_encounter_rewards(events, rewards_before_replay)
        self.assertEqual((result["status"], result["reason"], result["elapsed_seconds"], result["reward"]),
                         ("censored", "time_cap", 3, None))
        self.assertEqual((result["controls"]["time_cap_seconds"], result["controls"]["arm"]), (3, "private"))
        self.assertTrue(any(event.get("action_error") == "unknown completed replay" for event in events))
        self.assertEqual(report["review_input_wall_seconds"]["other_replay"], 0)
        self.assertEqual(report["furthest_boss_count"], 1)
        self.assertEqual([(trace.is_dropped, trace.rewards) for trace in traces], [(True, {})] * 40)

    @unittest.skipUnless(importlib.util.find_spec("prime_rl") and importlib.util.find_spec("prime_rl.orchestrator")
                         and importlib.util.find_spec("msgspec"),
                         "install the pinned trainer extras")
    async def test_prime_grpo_keeps_on_time_review_tokens(self):
        import numpy as np
        import verifiers.v1 as vf
        from verifiers.v1.trace import AgentInfo, PolicySpan, TrainRunInfo, TrainWorkInfo
        from verifiers.v1.types import AssistantMessage
        from prime_rl.orchestrator.algo import build_algorithm
        from prime_rl.orchestrator.trajectories import trace_to_samples
        from training.launch import recipe_config
        from uldir.race import RACE_REWARD
        from uldir_raid.env import mask_unapplied

        config = recipe_config("test", dry_run=True)
        algo = build_algorithm(config.orchestrator.train.algo, clients=None)
        run = TrainRunInfo(id="fixture", work=TrainWorkInfo(step=1, policy=PolicySpan(start=0, end=0)))
        episodes = []
        for i, reward in enumerate((8.0, 7.875)):
            race_id = f"race-{i}"
            traces = []
            for seat in range(40):
                nodes = [vf.MessageNode.model_construct(
                    parent=0 if j == 1 else None, message=AssistantMessage(content="act"), sampled=True,
                    token_ids=np.array([1, 2], dtype=np.int32), mask=np.array([False, True]),
                    logprobs=np.array([-1.], dtype=np.float32)) for j in range(3)]
                trace = vf.Trace.model_construct(id=f"{i}/{seat}", nodes=nodes, ok=True, is_completed=True,
                                                 agent=AgentInfo.model_construct(name="raider", trainable=True))
                trace.info["uldir_race"] = {"race_id": race_id, "guild": f"guild-{seat // 20}", "seat": seat % 20,
                                            "status": "cleared", "checkpoint_step": 0,
                                            "adapter_version": "sha256:" + "b" * 64}
                trace.record_reward(RACE_REWARD, reward)
                mask_unapplied(trace, {0})
                traces.append(trace)
            episodes.append(vf.Episode.model_construct(id=race_id, ok=True, traces=traces, run=run))
        await algo.score_group(episodes)
        for i, episode in enumerate(episodes):
            for trace in episode.traces:
                self.assertEqual(trace.nodes[0].advantages.tolist(), [0.0625 if i == 0 else -0.0625])
                sample, = trace_to_samples(trace)
                self.assertEqual(list(sample.mask), [False, True, False, False])
                self.assertEqual(list(sample.logprobs), [0., -1., 0., 0.])
                self.assertEqual([n["node"] for n in trace.info["uldir_unapplied"]], [1, 2])
