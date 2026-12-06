import json
import unittest

from uldir.relay import resolve_relay
from uldir.results import compare, majority_error_bound, observations, thread_evidence
from uldir.scoreboard import BOSSES, score_realm


class RaceTests(unittest.TestCase):
    def test_window_and_completion(self):
        for left, right in ((None, 0), (0, None), (None, None), (1, 3002)):
            self.assertEqual(resolve_relay(left, right, handle_blast=True).checkpoint, 0)
        self.assertEqual(resolve_relay(3000, 0).checkpoint, 1)
        self.assertTrue(resolve_relay(0, 3000, handle_blast=True).cleared)
        with self.assertRaises(ValueError):
            resolve_relay(-1, 1)

    def test_one_lockout_and_repeated_telemetry(self):
        def events(mapping):
            for tick, (boss, instance) in enumerate(mapping):
                for state in ("in_progress", "done"):
                    yield "ULDIR_EVENT " + json.dumps(dict(
                        v=1, map=1861, difficulty=16, instance=instance, boss=boss, state=state, tick_ms=tick))
        split = list(events((boss, 1 + i % 2) for i, boss in enumerate(BOSSES)))
        self.assertEqual(score_realm(split)["furthest_boss_count"], 4)
        together = list(events((boss, 1) for boss in BOSSES))
        self.assertEqual(score_realm("chat | " + line for line in together)["events"], 0)
        result = score_realm(together + together)
        self.assertTrue(result["cleared"])
        self.assertEqual(result["events"], 16)
        self.assertEqual(result["pulls_started"], 8)
        with self.assertRaises(ValueError):
            score_realm(together[1:])

    def test_archive_is_the_sampling_unit(self):
        rows = []
        for parent, copies in (("a", 3), ("b", 1)):
            for j in range(copies):
                for arm in ("replay", "forum"):
                    cleared = parent == "a" and arm == "forum"
                    rows.append(dict(scenario="relay-practice", model="frozen", generation=2, pull_budget=8,
                                     lineage=parent, replicate=j, arm=arm, first_clear_pull=8 if cleared else None))
        result = compare(rows)
        self.assertEqual(result["clear_rate_difference"], 0.5)
        self.assertEqual(result["pulls_saved"], 0.5)
        self.assertEqual(result["independent_histories"], 2)
        with self.assertRaises(ValueError):
            compare(rows[:-1])
        self.assertAlmostEqual(majority_error_bound(40, 0.7), 0.0407622)

    def test_native_receipts_count_once_and_reposts_are_one_source(self):
        two_seats = [{"info": {"uldir": {"generation": 2, "receipt": {"rows": [{"generation": 1}, {"generation": 2}]}}},
                      "calls": [{"usage": {"prompt_tokens": 8, "cached_input_tokens": 2, "completion_tokens": 3}}]}] * 2
        self.assertEqual(list(observations([{"traces": two_seats}], 2)),
                         [{"generation": 2, "provider_tokens": 26, "protocol": []}])
        posts = [dict(id=i, guild=str(i), thread_id=1, evidence=["wipe-1"]) for i in range(1, 41)]
        self.assertEqual(thread_evidence({"forum": posts, "replays": []}, 1),
                         dict(visible_posts=40, posting_guilds=40, distinct_cited_pulls=1,
                              prospective_test_pulls_visible=0))
