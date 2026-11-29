import math
from types import SimpleNamespace
import unittest

from training.credit import check_sampled_node, score_chains
from training.rewards import generation_returns, leave_one_out, practice_finish_seconds, race_reward


def node():
    return SimpleNamespace(mask=[False, True, True], token_ids=[1, 2, 3],
                           logprobs=[-1.0, -0.25],
                           weight_versions=[SimpleNamespace(start=0, end=2, version="4")])


class Rewards(unittest.TestCase):
    def test_deadline_free(self):
        self.assertEqual(race_reward(False, 0, 120, .1), -1)
        self.assertEqual(race_reward(True, 10**12, 120), 1)
        self.assertAlmostEqual(race_reward(True, 120, 120, .1), 1.05)
        self.assertGreater(race_reward(True, 10**12, 120, .1), 1)
        for cleared, elapsed, tau, beta in [(1, 0, 120, 0), (True, -1, 10, .1),
                                           (True, math.nan, 1, 0), (True, 3, 0, .1), (True, 3, 4, .2)]:
            with self.assertRaises(ValueError):
                race_reward(cleared, elapsed, tau, beta)

    def test_returns(self):
        self.assertEqual(generation_returns((-1, 1)), (0, .5))
        self.assertEqual(generation_returns((-1, 1), "race"), (-.5, .5))
        self.assertEqual(leave_one_out([(0, .5), (0, -.5)]), [(0, 1), (0, -1)])
        with self.assertRaises(ValueError):
            leave_one_out([(1, 1)])

    def test_practice_latency_prices_waits_and_failed_waves(self):
        self.assertEqual(practice_finish_seconds(0, 2, 9000, 10000), 12)
        early = practice_finish_seconds(0, 2, 8000, 8000)
        late = practice_finish_seconds(0, 2, 128000, 128000)
        self.assertGreater(race_reward(True, early, 120, .1), race_reward(True, late, 120, .1))
        missing = practice_finish_seconds(0, 2, 1000, None)
        self.assertEqual(missing, 131)
        self.assertEqual(practice_finish_seconds(max(missing, early), 2, 8000, 8000), 141)

    def test_recipient_is_never_used_as_a_training_episode(self):
        trace = SimpleNamespace(info={"uldir": {"receipt": {"donor_hash": "sealed"}}})
        with self.assertRaisesRegex(ValueError, "evaluation only"):
            score_chains([SimpleNamespace(traces=[trace])], "lineage", lambda _: [], None, None)

    def test_uncaptured_or_stale_sampler_history(self):
        sample = node()
        check_sampled_node(sample)
        sample.logprobs.pop()
        with self.assertRaisesRegex(ValueError, "behavior"):
            check_sampled_node(sample)
        sample = node()
        sample.weight_versions[0].start = 1
        with self.assertRaisesRegex(ValueError, "version"):
            check_sampled_node(sample)

    def test_independent_chains_not_actor_votes(self):
        first = {"condition": "easy", "seats": 1, "race_rewards": [-1, 1],
                 "guild_rewards": {"guild-a": [-1, 1], "guild-b": [-1, -1]}}
        second = {"condition": "easy", "seats": 1, "race_rewards": [1, -1],
                  "guild_rewards": {"guild-a": [-1, -1], "guild-b": [1, -1]}}
        episodes = []
        for i, receipt in enumerate((first, second)):
            traces = [
                SimpleNamespace(info={"uldir": {"guild": g, "generation": t, "seat": 0, "receipt": receipt}},
                                nodes=[node()], advantage=None)
                for t in (1, 2) for g in receipt["guild_rewards"]
            ]
            episodes.append(SimpleNamespace(id=str(i), traces=traces))

        def assign(arm):
            score_chains(episodes, arm, lambda eps: ((e, t) for e in eps for t in e.traces),
                         lambda t, a: setattr(t, "advantage", a), lambda t: t.nodes)
            return [t.advantage for t in episodes[0].traces]

        self.assertEqual(assign("lineage"), [0, 0, 1, 1])
        self.assertEqual(assign("race"), [-1, -1, 1, 1])
        self.assertEqual(assign("guild"), [0, -1, 1, 0])
        episodes[1].traces.append(episodes[1].traces[-1])
        with self.assertRaisesRegex(ValueError, "roster"):
            assign("lineage")
        del episodes[1].traces[-2:]
        with self.assertRaisesRegex(ValueError, "roster"):
            assign("lineage")
