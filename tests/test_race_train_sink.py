"""Exercise the full-race comparison through Prime's batch and annotation APIs."""

import importlib.util
from pathlib import Path
import unittest


def race_episode(group, race_id, score, *, count=40, checkpoint=0, dispatched=0, digest="a", status="cleared"):
    import verifiers.v1 as vf
    from verifiers.v1.types import AssistantMessage, UserMessage, WeightVersionSpan

    from uldir.race import RACE_REWARD
    from uldir_raid.env import mask_unapplied

    task = vf.TraceTask(type="RaidTask", data=vf.TaskData(idx=0, prompt=None))
    traces = []
    for i in range(count):
        nodes = [
            vf.MessageNode(message=UserMessage(content="Pull Taloc"), token_ids=[1], mask=[False]),
            vf.MessageNode(parent=0, message=AssistantMessage(content="cast"), sampled=True,
                           token_ids=[2], mask=[True], logprobs=[-0.25],
                           weight_versions=[WeightVersionSpan(version=str(checkpoint), start=0, end=1)]),
            vf.MessageNode(parent=1, message=AssistantMessage(content="late reply"), sampled=True,
                           token_ids=[3], mask=[True], logprobs=[-0.5]),
        ]
        info = {"race_id": race_id, "guild": f"guild-{i // 20}", "seat": i % 20, "status": status,
                "checkpoint_step": checkpoint, "adapter_version": "sha256:" + digest * 64}
        trace = vf.Trace(
            id=f"{race_id}/{i}", task=task, agent=vf.AgentInfo(config=vf.AgentConfig(), trainable=True),
            nodes=nodes, ok=True, is_completed=True, info={"uldir_race": info},
        )
        if status == "cleared":
            trace.record_reward(RACE_REWARD, score)
        else:
            trace.drop("uncleared race")
        mask_unapplied(trace, {1})
        traces.append(trace)
    episode = vf.Episode(env=vf.EnvInfo(id="uldir-raid", name="mythic-uldir"), task=task,
                         group=vf.GroupInfo(id=group), traces=traces, ok=True)
    episode.record_run(vf.TrainRunInfo(id="run", work=vf.TrainWorkInfo(
        step=dispatched + 1, policy=vf.PolicySpan(start=dispatched, end=dispatched))))
    return episode


@unittest.skipUnless(importlib.util.find_spec("prime_rl") and importlib.util.find_spec("prime_rl.orchestrator")
                     and importlib.util.find_spec("msgspec"), "install the pinned trainer")
class RaceShipmentTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        from prime_rl.orchestrator.envs import TrainEnvs
        from prime_rl.orchestrator.train_sink import TrainSink
        from prime_rl.orchestrator.types import Progress
        from training.launch import recipe_config

        config = recipe_config("test", dry_run=True).orchestrator
        source, = config.train.source
        envs = TrainEnvs([source], {("train", source.resolved_name): source.serve.address}, Path.cwd(), clients=None)
        self.sink = TrainSink(config, tokenizer=None, train_envs=envs, progress=Progress(), batch_size=config.batch_size)

    async def test_ships_both_full_races_with_opposite_advantages(self):
        from prime_rl.orchestrator.annotations import stamp_batch

        faster = race_episode("paired", "faster", 8.0)
        slower = race_episode("paired", "slower", 7.875)
        self.assertIsNone(await self.sink.add(faster))
        batch = await self.sink.add(slower)
        self.assertIsNotNone(batch)

        expected = {trace.id: advantage for episode, advantage in ((faster, 0.0625), (slower, -0.0625))
                    for trace in episode.traces}
        self.assertEqual(len(batch.samples), 80)
        self.assertEqual({sample.trace_id for sample in batch.samples}, set(expected))
        for sample in batch.samples:
            self.assertEqual(sample.mask.tolist(), [False, True, False])
            self.assertEqual(sample.advantages.tolist(), [0.0, expected[sample.trace_id], 0.0])

        annotations = stamp_batch(batch.cohort.effective.vf_episodes, step=1)
        self.assertEqual({row["trace_id"]: row["info"]["advantage"] for row in annotations}, expected)
        self.assertEqual({row["info"]["ship"]["step"] for row in annotations}, {1})

    async def test_discards_ineligible_pairs_before_they_fill_a_batch(self):
        cases = {
            "tied": {"score": 8.0},
            "incomplete": {"count": 39},
            "censored": {"status": "censored"},
            "different checkpoint": {"checkpoint": 1, "dispatched": 1},
            "dispatch mismatch": {"checkpoint": 1},
            "different adapter": {"digest": "b"},
        }
        for group, changes in cases.items():
            with self.subTest(group=group):
                right = {"score": 7.875, **changes}
                self.assertIsNone(await self.sink.add(race_episode(group, f"{group}-left", 8.0)))
                self.assertIsNone(await self.sink.add(race_episode(group, f"{group}-right", **right)))
                self.assertEqual(self.sink.batch_progress(), (0, 80))

    async def test_does_not_queue_race_with_a_seat_on_only_discarded_branches(self):
        from verifiers.v1.semantic import ParentLink

        left = race_episode("paired", "left", 8.0)
        right = race_episode("paired", "right", 7.875)
        right.traces[0].nodes[-1].semantic_parents = [ParentLink(node=1, type="compaction_attempt")]
        self.assertIsNone(await self.sink.add(left))
        self.assertIsNone(await self.sink.add(right))
        self.assertEqual(self.sink.batch_progress(), (0, 80))
