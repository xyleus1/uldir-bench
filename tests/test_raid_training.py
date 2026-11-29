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
        from verifiers.v1.types import AssistantMessage, Usage
        from verifiers.v1.utils.loaders import load_environment
        from uldir.forum import RaceArchive
        from uldir.race import CompletedPull

        class Bridge:
            characters = tuple(f"character-{i}" for i in range(20))
            opening_snapshot = "a" * 64

            def __init__(self, name):
                self.name = name
                self.attempts = 0
                self.moved = [asyncio.Event() for _ in self.characters]

            async def wait_pull(self, observer):
                self.attempts += 1
                if self.name == "guild-1":
                    await asyncio.Future()
                await asyncio.gather(*(event.wait() for event in self.moved))
                for event in self.moved:
                    event.clear()
                boss = BOSSES[self.attempts - 1]
                self.last_terminal_unix_ms = self.attempts * 100 + 1
                lines = tuple(MARKER + json.dumps({"v": 1, "map": 1861, "difficulty": 16, "instance": 4,
                                                   "boss": boss, "state": state, "tick_ms": self.attempts * 100 + i})
                              for i, state in enumerate(("in_progress", "done")))
                for line in lines:
                    observer(line)
                return CompletedPull(lines, ({"elapsed_ms": 0, "message": "player spell cast"},))

            def audit(self, cutoff, guild):
                if cutoff != 801 or guild["pulls_completed"] != (8 if self.name == "guild-0" else 0):
                    raise ValueError("unexpected final realm state")

            async def observe(self, seat):
                return {"character": self.characters[seat]}

            async def act(self, seat, lua):
                if self.name == "guild-1":
                    # This guild is still attempting its first boss when the other guild clears.
                    await asyncio.sleep(.02)
                self.moved[seat].set()
                return "moved"

        class Agent:
            def __init__(self):
                self.traces = []

            @asynccontextmanager
            async def interaction(self, player):
                trace = vf.Trace.model_construct(
                    id=str(len(self.traces)), nodes=[], ok=True,
                    agent=AgentInfo.model_construct(name="raider", trainable=True))
                self.traces.append(trace)
                usage = Usage(prompt_tokens=5, cached_input_tokens=3, completion_tokens=2)
                trace.calls.append(ModelCall(model="fixture", usage=usage if len(self.traces) % 2 else None))
                reviewed = set()

                async def turn(payload):
                    view = json.loads(payload)
                    await asyncio.sleep(.001)
                    if view["phase"] == "play":
                        action = {"action": "lua", "code": "move()"}
                    elif view["pull"] not in reviewed:
                        reviewed.add(view["pull"])
                        action = {"action": "replay", "replay_id": view["own_replay"]}
                    else:
                        action = {"action": "ready"}
                    text = json.dumps(action)
                    trace.nodes.append(vf.MessageNode.model_construct(
                        message=AssistantMessage(content=text), sampled=True, token_ids=np.array([1]),
                        mask=np.array([True]), logprobs=np.array([-1.])))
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
            with RaceArchive(folder / "board", "forum") as board:
                events = []
                await asyncio.wait_for(env._run_players(next(iter(env.taskset)), SimpleNamespace(raider=agent),
                                                        bridges, board, {}, events.append, folder, "test"), 45)
                result = json.loads((folder / "result.json").read_text())
        self.assertEqual((result["status"], result["winner"]), ("cleared", "guild-0"))
        self.assertEqual(len(result["traces"]), 40)
        self.assertEqual(result["opening_snapshot"], "a" * 64)
        self.assertEqual(result["models"], ["fixture"])
        self.assertEqual(result["usage"], {"model_calls": 40, "calls_with_usage": 20,
                                          "calls_with_cache_usage": 20, "input_tokens": 160,
                                          "cached_input_tokens": 60, "completion_tokens": 40})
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
