from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
from subprocess import CompletedProcess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from uldir.__main__ import main
from uldir.race import REWARD_VERSION
from uldir.scoreboard import BOSSES


def _manifest(path, port, snapshot="a" * 64):
    path.parent.mkdir()
    journal = path.with_name("realm.log")
    journal.touch()
    path.write_text(json.dumps({"build": 35662, "opening_snapshot": snapshot, "guilds": {
        "guild-0": {"realm_log": journal.name, "rpc_url": f"http://localhost:{port}/rpc"},
    }}), encoding="utf-8")


class BenchmarkTests(unittest.TestCase):
    def _invoke(self, *arguments):
        stdout = io.StringIO()
        with patch("sys.argv", ["uldir", *map(str, arguments)]), redirect_stdout(stdout):
            main()
        return json.loads(stdout.getvalue())

    def test_dry_run_previews_presets_explicit_roster_and_cap(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifests = ("--forum-realms", root / "forum.json", "--no-forum-realms", root / "off.json")
            with patch("uldir.benchmark.subprocess.run", side_effect=AssertionError("dry-run launched a race")):
                test = self._invoke("benchmark", "--mode", "test", *manifests, "--dry-run")
                live = self._invoke("benchmark", "--mode", "live", *manifests, "--dry-run")
                custom = self._invoke("benchmark", "--mode", "test", "--agents", 60, "--difficulty", "mythic",
                                      "--time-cap", 915, *manifests, "--dry-run")

        self.assertEqual((test["guilds"], test["agents"], test["time_cap_seconds"]), (2, 40, 7200))
        self.assertEqual((live["scale"], live["guilds"], live["agents"]), ("real", 100, 2000))
        self.assertEqual((custom["guilds"], custom["agents"], custom["time_cap_seconds"]), (3, 60, 915))

    def test_bad_agents_difficulty_or_cap_exits_before_configuration(self):
        for flag, value in (("--agents", 35), ("--difficulty", "heroic"), ("--time-cap", 0)):
            with self.subTest(flag=flag), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                self._invoke("run", "--mode", "test", flag, value, "--dry-run")
            self.assertEqual(error.exception.code, 2)

    def test_pair_saves_clear_and_cap_with_separate_realms(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            forum, private = root / "with/realms.json", root / "without/realms.json"
            _manifest(forum, 9101)
            _manifest(private, 9102)
            output = root / "benchmark"
            runs = []
            policy = {"mode": "frozen", "model": "policy", "adapter_version": "base"}
            private_policy = policy.copy()
            controls = {"reward_version": REWARD_VERSION, "guild_count": 1, "seats_per_guild": 20,
                        "difficulty": "mythic", "time_cap_seconds": 100}

            def finish_race(args, *, env, stdout):
                enabled = args[args.index("--forum") + 1] == "on"
                arm = "forum" if enabled else "private"
                elapsed = 80 if enabled else 100
                runs.append((arm, args[args.index("--realms") + 1], args[args.index("--time-cap") + 1]))
                destination = Path(args[args.index("--output-dir") + 1])
                directory = destination / "races" / f"{arm}-race"
                directory.mkdir(parents=True)
                receipt = {"race_id": directory.name, "scale": "test", "status": "cleared" if enabled else "censored",
                           "elapsed_seconds": elapsed, "winner": "guild-0" if enabled else None,
                           "reason": None if enabled else "time_cap", "controls": {**controls, "arm": arm},
                           "policy": policy if enabled else private_policy,
                           "opening_snapshot": "a" * 64, "references": {"manual": "b" * 64},
                           "guilds": {"guild-0": {"lockouts": {"1": list(BOSSES)}}},
                           "furthest_boss_count": 8 if enabled else 0, "reward": 8 if enabled else None,
                           "usage": {"completion_tokens": 500}}
                (directory / "result.json").write_text(json.dumps(receipt), encoding="utf-8")
                events = [{"event": "race_started", "scale": "test", "arm": arm, "seconds": 0,
                           "reward_version": REWARD_VERSION}]
                if not enabled:
                    events.append({"event": "race_timed_out", "seconds": elapsed})
                (directory / "events.jsonl").write_text("".join(json.dumps(event) + "\n" for event in events),
                                                        encoding="utf-8")
                return CompletedProcess(args, 0)

            options = ("benchmark", "--mode", "test", "--agents", 20, "--time-cap", 100,
                       "--forum-realms", forum, "--no-forum-realms", private)
            with patch("uldir.benchmark.subprocess.run", side_effect=finish_race):
                comparison = self._invoke(*options, "--output-dir", output)
                self.assertEqual(runs, [("forum", str(forum), "100"), ("private", str(private), "100")])
                private_policy["adapter_version"] = "other"
                mismatch = root / "mismatch"
                stderr = io.StringIO()
                with redirect_stderr(stderr), self.assertRaises(SystemExit) as error:
                    self._invoke(*options, "--output-dir", mismatch)
                self.assertEqual(error.exception.code, 2)
                self.assertIn("different policy", stderr.getvalue())
                self.assertFalse((mismatch / "comparison.json").exists())
                self.assertTrue((mismatch / "forum/races/forum-race/result.json").is_file())
            self.assertEqual(comparison["forum"]["clear_seconds"], 80)
            self.assertIsNone(comparison["no_forum"]["clear_seconds"])
            self.assertEqual(comparison["no_forum"]["progress_at_seconds"]["100"], 0)
            self.assertEqual(comparison["no_forum"]["reason"], "time_cap")
            self.assertEqual(json.loads((output / "comparison.json").read_text(encoding="utf-8")), comparison)

    def test_preflight_rejects_reused_or_unmatched_allocations(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            forum, private = root / "with/realms.json", root / "without/realms.json"
            _manifest(forum, 9101)
            _manifest(private, 9102, snapshot="b" * 64)
            output = root / "benchmark"
            for other, message in ((forum, "distinct realm"), (private, "opening snapshot")):
                stderr = io.StringIO()
                with (self.subTest(other=other), redirect_stderr(stderr), self.assertRaises(SystemExit) as error):
                    self._invoke("benchmark", "--mode", "test", "--agents", 20, "--forum-realms", forum,
                                 "--no-forum-realms", other, "--output-dir", output)
                self.assertEqual(error.exception.code, 2)
                self.assertIn(message, stderr.getvalue())
                self.assertFalse(output.exists())
