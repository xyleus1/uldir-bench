import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from uldir.race_report import race_report
from uldir.scoreboard import BOSSES


class RaceReportTests(unittest.TestCase):
    def test_overlapping_guild_reviews_and_distinct_artifacts(self):
        def phase(event, guild, sec):
            return {"event": event, "seconds": sec, "absolute_monotonic": 100 + sec, "guild": guild, "pull": 1}

        def action(kind, start, end, **extra):
            return {"event": "seat_action", "phase": "review", "action": kind, "decision_started": 100 + start,
                    "finished": 100 + end, **extra}

        events = [dict(phase("race_started", None, 0), scale="test"), phase("review_started", "a", 1),
                  phase("review_started", "b", 3), action("replay", 4, 7, replay_id="a:1"),
                  action("replay", 6, 8, replay_id="a:1"), action("search", 9, 10),
                  action("evidence", 9, 10, thread_id=7),
                  action("evidence", 10, 11, thread_id=404, action_error="unknown thread"),
                  phase("review_finished", "a", 11), action("post", 10, 13),
                  action("replay", 12, 13, replay_id="missing", action_error="unknown replay"),
                  phase("review_finished", "b", 13),
                  action("post", 14, 16, applied_before_clear=False)]
        models, snapshot = ["raider-checkpoint"], "a" * 64
        usage = {"model_calls": 3, "calls_with_usage": 2, "calls_with_cache_usage": 0,
                 "input_tokens": 84, "cached_input_tokens": None, "completion_tokens": 16}
        result = {"status": "cleared", "race_id": "one", "winner": "a", "scale": "test", "elapsed_seconds": 15,
                  "total_pulls": 31, "reward": -15/3600, "guilds": {"a": {"lockouts": {"1": BOSSES}}},
                  "furthest_boss_count": 8, "models": models, "opening_snapshot": snapshot, "usage": usage}
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
            (path / "result.json").write_text(json.dumps(result))
            row = race_report(path)
        self.assertTrue(row["verified_clear"])
        self.assertEqual((row["models"], row["opening_snapshot"], row["usage"]), (models, snapshot, usage))
        self.assertEqual(row["review_actions"], {"post": 1, "search": 1, "replay": 2, "evidence": 1})
        self.assertEqual(row["distinct_replays_opened"], 1)
        self.assertEqual((row["review_phase_guild_seconds"], row["review_phase_wall_seconds"]), (20, 12))
        self.assertEqual(row["artifact_decision_wall_seconds"], 8)

    def test_interrupted_log_and_infrastructure_receipt(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            events = [{"event": "race_started", "scale": "real", "seconds": 0},
                      {"event": "pull_started", "guild": "a", "pull": 1, "seconds": 0},
                      {"event": "pull_finished", "guild": "a", "pull": 1, "instance": 8,
                       "boss": "taloc", "killed": True, "seconds": 2},
                      {"event": "review_started", "guild": "a", "pull": 1, "seconds": 3},
                      {"event": "pull_started", "guild": "b", "pull": 1, "seconds": 4}]
            (path / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events) + '{"par')
            partial = race_report(path)
            self.assertEqual((partial["status"], partial["scale"], partial["total_pulls"]),
                             ("unfinalized", "real", 2))
            self.assertEqual((partial["elapsed_seconds"], partial["observed_seconds"]), (None, 4))
            self.assertEqual((partial["review_phase_wall_seconds"], partial["furthest_boss_count"]), (1, 1))
            self.assertIsNone(partial["usage"])
            self.assertIsNone(partial["models"])
            self.assertIsNone(partial["opening_snapshot"])
            (path / "events.jsonl").unlink()
            (path / "result.json").write_text(json.dumps({"status": "censored", "reason": "infrastructure"}))
            failed = race_report(path)
            self.assertIsNone(failed["review_actions"])
            self.assertEqual(failed["reason"], "infrastructure")
            self.assertFalse(failed["verified_clear"])
