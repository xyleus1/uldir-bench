from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from uldir.race_report import race_report
from uldir.scoreboard import BOSSES


class RaceReportTests(unittest.TestCase):
    def test_confirmed_cast_matches_published_pull_and_trace(self):
        policy = {"served_model": "raider-checkpoint"}
        sample = {"race_id": "race-one", "guild": "a", "seat": 0, "pull": 1, "replay_id": "clip-one",
                  "trace": "trace-one", "cast": {"spell_id": 100}, **policy}
        receipt = {"status": "censored", "reason": "operator_stop", "race_id": "race-one", "policy": policy,
                   "action_sample": "raid-action.json", "traces": {"a/0": "trace-one"}}
        published = {"event": "replay_published", "guild": "a", "pull": 1, "replay_id": "clip-one"}

        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "events.jsonl").write_text(json.dumps(published) + "\n", encoding="utf-8")

            def save_action(action):
                raw = json.dumps(action).encode()
                (path / "raid-action.json").write_bytes(raw)
                receipt["action_sample_sha256"] = sha256(raw).hexdigest()
                (path / "result.json").write_text(json.dumps(receipt), encoding="utf-8")

            save_action(sample)
            self.assertEqual(race_report(path)["pilot"]["confirmed_cast"],
                             {"seat": "a/0", "replay_id": "clip-one", "spell_id": 100})
            (path / "raid-action.json").write_text(json.dumps(sample, indent=2), encoding="utf-8")
            self.assertIsNone(race_report(path)["pilot"]["confirmed_cast"])

            for field, value in (("trace", "trace-two"), ("pull", 2), ("served_model", "another-model")):
                with self.subTest(field=field):
                    save_action({**sample, field: value})
                    self.assertIsNone(race_report(path)["pilot"]["confirmed_cast"])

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
        self.assertEqual(row["reward"], -15 / 3600)
        self.assertIsNone(row["encounters"])

    def test_censored_race_reports_milestones_and_overtime_without_a_final_reward(self):
        version = "boss-progress-overtime-v1"

        def finished(guild, pull, boss, at, duration, baseline, reward, *, killed=True, overtime=0, points=1):
            return {"event": "pull_finished", "seconds": at, "guild": guild, "pull": pull, "instance": 1,
                    "boss": boss, "killed": killed, "duration_seconds": duration, "baseline_seconds": baseline,
                    "overtime_seconds": overtime, "boss_points": points, "cumulative_reward": reward}

        loss = 1 / 120
        events = [{"event": "race_started", "scale": "test", "seconds": 0, "reward_version": version},
                  finished("a", 1, "taloc", 500, 475, 415, -loss, killed=False, overtime=60, points=0),
                  finished("a", 2, "taloc", 1000, 410, 415, 1 - loss),
                  finished("b", 1, "taloc", 1500, 395, 415, 1 - loss, points=0),
                  finished("a", 3, "mother", 1910, 305, 305, 2 - loss),
                  {"event": "pull_started", "seconds": 2000, "guild": "a", "pull": 4, "boss": "vectis"}]
        receipt = {"status": "censored", "elapsed_seconds": 2000, "reward": None,
                   "controls": {"reward_version": version}}
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "events.jsonl").write_text("".join(json.dumps(event) + "\n" for event in events))
            (path / "result.json").write_text(json.dumps(receipt))
            row = race_report(path)

        self.assertEqual(row["reward_version"], version)
        self.assertFalse(row["verified_clear"])
        self.assertIsNone(row["reward"])
        self.assertEqual(row["observed_reward"], 2 - loss)
        self.assertEqual(row["milestone_seconds"], [1000, 1910])
        self.assertEqual(row["progress_at_seconds"], {"1800": 1, "3600": None, "7200": None})
        self.assertEqual(row["encounters"], {
            "taloc": {"baseline_seconds": 415, "kill_duration_seconds": [410, 395], "completed_wipes": 1,
                      "overtime_seconds": 60},
            "mother": {"baseline_seconds": 305, "kill_duration_seconds": [305], "completed_wipes": 0,
                       "overtime_seconds": 0},
        })

    def test_verified_clear_remains_at_eight_after_the_race_ends(self):
        version = "boss-progress-overtime-v1"
        events = [{"event": "race_started", "scale": "test", "seconds": 0, "reward_version": version}]
        baselines = (415, 305, 290, 560, 485, 215, 560, 535)
        for pull, (boss, baseline) in enumerate(zip(BOSSES, baselines, strict=True), 1):
            events.append({"event": "pull_finished", "seconds": 600 * pull, "guild": "a", "pull": pull,
                           "instance": 1, "boss": boss, "killed": True, "duration_seconds": baseline,
                           "baseline_seconds": baseline, "overtime_seconds": 0, "boss_points": 1,
                           "cumulative_reward": pull})
        receipt = {"status": "cleared", "winner": "a", "elapsed_seconds": 4800, "reward": 8,
                   "guilds": {"a": {"lockouts": {"1": BOSSES}}}}
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "events.jsonl").write_text("".join(json.dumps(event) + "\n" for event in events))
            (path / "result.json").write_text(json.dumps(receipt))
            row = race_report(path)

        self.assertTrue(row["verified_clear"])
        self.assertEqual(row["reward"], 8)
        self.assertEqual(row["progress_at_seconds"], {"1800": 3, "3600": 6, "7200": 8})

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
