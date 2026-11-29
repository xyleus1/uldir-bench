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
        self.assertIsNone(row["policy"])  # A historical model label alone did not verify a checkpoint.
        self.assertFalse(row["pilot"]["passed"])
        self.assertEqual((row["models"], row["opening_snapshot"], row["usage"]), (models, snapshot, usage))
        self.assertEqual(row["review_actions"], {"post": 1, "search": 1, "replay": 2, "evidence": 1})
        self.assertEqual(row["distinct_replays_opened"], 1)
        self.assertEqual((row["review_phase_guild_seconds"], row["review_phase_wall_seconds"]), (20, 12))
        self.assertEqual(row["artifact_decision_wall_seconds"], 8)
        self.assertIsNone(row["review_input_wall_seconds"])  # Older event logs lack observation timing.

    def test_review_requests_count_once_per_source_and_stop_at_first_clear(self):
        start = {"event": "race_started", "scale": "test", "seconds": 0, "absolute_monotonic": 100,
                 "review_observation_version": 1}

        def observation(guild, seat, kind, begin, end):
            return {"event": "review_observation", "phase": "review", "guild": guild, "seat": seat,
                    "source_kind": kind, "decision_started": 100 + begin, "finished": 100 + end}

        events = [start, observation("a", 0, "own_replay", 1, 4), observation("b", 7, "own_replay", 3, 6),
                  observation("b", 1, "forum", 2, 5), observation("a", 0, "other_replay", 7, 12),
                  observation("b", 0, "forum", 11, 15), observation("b", 2, "private", 6, 7)]
        receipt = {"status": "cleared", "winner": "a", "elapsed_seconds": 10,
                   "guilds": {"a": {"lockouts": {"1": BOSSES}}}}
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "result.json").write_text(json.dumps(receipt))
            log = path / "events.jsonl"
            log.write_text(json.dumps(start) + "\n")
            self.assertEqual(race_report(path)["review_input_wall_seconds"]["any"], 0)
            log.write_text("".join(json.dumps(e) + "\n" for e in events))
            self.assertEqual(race_report(path)["review_input_wall_seconds"],
                             {"any": 8, "own_replay": 5, "other_replay": 3, "forum": 3})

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
