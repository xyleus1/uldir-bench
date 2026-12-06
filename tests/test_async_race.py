import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from uldir.forum import RaceArchive
from uldir.race import CompletedPull, GUILD_COUNTS, run_race, SEATS
from uldir.scoreboard import BOSSES, MARKER


def record(instance, boss, state, tick, *, unix_ms=None):
    return MARKER + json.dumps({"v": 1, "map": 1861, "difficulty": 16, "instance": instance,
                                "boss": boss, "state": state, "tick_ms": tick,
                                "unix_ms": tick if unix_ms is None else unix_ms})


async def repull(*_):
    pass


class AsyncRaceTests(unittest.IsolatedAsyncioTestCase):
    async def test_guilds_exchange_findings_and_repull_independently(self):
        # The scripted drivers exercise the production race controller and real msgboard.
        # B kills Taloc and starts MOTHER while A is still reviewing its very first wipe.
        a_posted, b_posted, b_pulling = asyncio.Event(), asyncio.Event(), asyncio.Event()
        started = 7200.0
        now = [started]
        events = []
        finish_times = {("guild-0", 1): 6.0, ("guild-1", 1): 12.0,
                        ("guild-1", 2): 30.0, ("guild-0", 2): 750.0, ("guild-0", 9): 900.0}
        durations = {("guild-0", 1): 475_000, ("guild-1", 1): 414_000,
                     ("guild-1", 2): 415_000, ("guild-0", 2): 410_000, ("guild-0", 3): 335_125}
        with TemporaryDirectory() as tmp, RaceArchive(Path(tmp), "forum") as board:
            async def play(guild, pull, observe):
                if guild == "guild-1" and pull == 1:
                    await a_posted.wait()
                if guild == "guild-1" and pull == 3:
                    observe(record(42, "mother", "in_progress", 30, unix_ms=1_800_000))
                    b_pulling.set()
                    await asyncio.Future()  # This real start counts at cutoff.
                if guild == "guild-0" and pull == 2:
                    self.assertTrue(b_pulling.is_set())
                boss = BOSSES[max(0, pull - 2)]
                reset = "not_started" if guild == "guild-0" else "fail"
                start_ms = 600_000 * pull
                end_ms = start_ms + durations.get((guild, pull), 1_000)
                lines = (record(42, boss, "in_progress", 10 * pull, unix_ms=start_ms),
                         record(42, boss, reset if pull == 1 else "done", 10 * pull + 1, unix_ms=end_ms))
                observe(lines[0])
                if (guild, pull) in finish_times:
                    now[0] = started + finish_times[guild, pull]
                observe(lines[1])
                observe(lines[1])
                if guild == "guild-0" and pull == 1:
                    self.assertEqual(events[-1]["event"], "pull_finished")
                    self.assertEqual(events[-1]["reward_delta"], -60 / 7200)
                if guild == "guild-0" and pull == 9:
                    now[0] = started + 1000  # Replay collection after G'huun dies.
                return CompletedPull(lines, ({"elapsed_ms": 1200, "event": "runner arrived", "guild": guild},))

            async def review(guild, pull, replay):
                if guild == "guild-0" and pull == 1:
                    board.note(1, guild, "remember my route", key="route")
                    board.post(1, guild, "watch the last runner", key="runner", evidence=[replay])
                    a_posted.set()
                    await b_posted.wait()
                    feed = board.view(1, guild)
                    self.assertIn("remember my route", [item.get("text") for item in feed["private"]])
                    finding = next(item for item in feed["forum"] if item["text"] == "wait for both runners")
                    self.assertEqual(board.replay(1, guild, finding["evidence"][0])["checkpoint"], 1)
                    self.assertEqual(board.replay_clip(1, guild, finding["evidence"][0],
                                                       start_ms=1200)["events"][0]["guild"], "guild-1")
                    await b_pulling.wait()
                elif guild == "guild-1" and pull == 1:
                    await a_posted.wait()
                    finding = board.view(1, guild)["forum"][0]
                    self.assertEqual(board.replay(1, guild, finding["evidence"][0])["guild"], "guild-0")
                    self.assertEqual(board.replay_clip(1, guild, finding["evidence"][0],
                                                       start_ms=1200)["events"][0]["event"], "runner arrived")
                    self.assertEqual(finding["text"], "watch the last runner")
                elif guild == "guild-1" and pull == 2:
                    board.post(1, guild, "wait for both runners", key="timing", evidence=[replay])
                    b_posted.set()

            result = await asyncio.wait_for(run_race("test", board, play, review, clock=lambda: now[0],
                                                     on_event=events.append, time_cap_seconds=901), timeout=30)
            self.assertEqual((result["winner"], result["elapsed_seconds"], result["reward"]),
                             ("guild-0", 900, 8 - 90.125 / 7200))
            self.assertEqual(events[0]["reward_version"], "boss-progress-overtime-v1")
            self.assertEqual(result["total_pulls"], 12)
            self.assertEqual(result["guilds"]["guild-1"]["pulls_completed"], 2)
            self.assertEqual(result["guilds"]["guild-1"]["overtime_ms"], 0)
            self.assertEqual(result["guilds"]["guild-0"]["overtime_ms"], 90_125)
            self.assertEqual(result["guilds"]["guild-0"]["lockouts"]["42"], list(BOSSES))
            self.assertEqual(sum(e["event"] == "replay_published" for e in events), 11)
            payouts = [event for event in events if event["event"] == "pull_finished"]
            self.assertEqual([(event["guild"], event["pull"], event["killed"]) for event in payouts],
                             [("guild-0", 1, False), ("guild-1", 1, False), ("guild-1", 2, True),
                              *(("guild-0", pull, True) for pull in range(2, 10))])
            self.assertEqual([(e["duration_seconds"], e["baseline_seconds"], e["overtime_seconds"], e["boss_points"])
                              for e in payouts[:5]],
                             [(475, 415, 60, 0), (414, 415, 0, 0), (415, 415, 0, 1), (410, 415, 0, 0),
                              (335.125, 305, 30.125, 1)])
            expected_deltas = [-60 / 7200, 0, 1, 0, 1 - 30.125 / 7200, *([1] * 6)]
            for event, expected in zip(payouts, expected_deltas, strict=True):
                self.assertAlmostEqual(event["reward_delta"], expected)
            self.assertAlmostEqual(sum(event["reward_delta"] for event in payouts), result["reward"])
            self.assertEqual(payouts[-1]["cumulative_reward"], result["reward"])
            announced, = [e for e in events if e["event"] == "race_won"]
            self.assertEqual((announced["guild"], announced["boss"], announced["seconds"]), ("guild-0", "ghuun", 900))

    async def test_distinct_lockouts_cannot_be_pooled_and_censored_races_have_no_reward(self):
        stop = asyncio.Event()
        events = []
        with TemporaryDirectory() as tmp, RaceArchive(Path(tmp), "forum") as board:
            async def play(guild, pull, observe):
                if guild == "guild-1":
                    await asyncio.Future()  # Dispatched, never observed a start.
                instance, boss = (2 if pull <= 4 else 3), BOSSES[pull - 1]
                lines = tuple(record(instance, boss, state, 2 * pull + i)
                              for i, state in enumerate(("in_progress", "done")))
                for line in lines:
                    observe(line)
                return CompletedPull(lines, ({"elapsed_ms": 0},))

            async def review(guild, pull, replay):
                if pull == 8:
                    stop.set()

            result = await run_race("test", board, play, review, on_event=events.append, stop=stop, time_cap_seconds=60)
            self.assertEqual((result["status"], result["winner"], result["reward"]), ("censored", None, None))
            self.assertEqual(result["reason"], "operator_stop")
            self.assertEqual((result["total_pulls"], result["furthest_boss_count"]), (8, 4))
            self.assertEqual([e["boss_points"] for e in events if e["event"] == "pull_finished"],
                             [1, 1, 1, 1, 0, 0, 0, 0])

    async def test_scale_changes_only_guild_count_and_requires_observed_start(self):
        self.assertEqual(SEATS, 20)
        self.assertEqual(GUILD_COUNTS, {"test": 2, "real": 100})
        with TemporaryDirectory() as tmp, RaceArchive(Path(tmp), "forum") as board:
            seen = set()
            stop = asyncio.Event()

            async def play(guild, pull, observe):
                seen.add(guild)
                if len(seen) == 100:
                    stop.set()
                await asyncio.Future()

            result = await run_race("real", board, play, None, stop=stop)
            self.assertEqual((len(seen), result["seats_per_guild"], result["total_pulls"]), (100, 20, 0))

    async def test_time_cap_drains_confirmed_replays_and_ignores_encounters_at_deadline(self):
        now = [100.0]
        confirmed, late = asyncio.Event(), asyncio.Event()
        events = []
        with TemporaryDirectory() as tmp, RaceArchive(Path(tmp), "private") as board:
            async def play(guild, pull, observe):
                lines = (record(42, "taloc", "in_progress", 10), record(42, "taloc", "done", 11))
                if guild == "guild-0":
                    observe(lines[0])
                    observe(lines[1])
                    confirmed.set()
                    await late.wait()
                else:
                    await confirmed.wait()
                    now[0] = 109.0
                    observe(lines[0])
                    now[0] = 110.0
                    observe(lines[1])
                    late.set()
                return CompletedPull(lines, ())

            result = await asyncio.wait_for(run_race("test", board, play, repull, clock=lambda: now[0],
                                                     on_event=events.append, time_cap_seconds=10), timeout=5)
            self.assertEqual((result["status"], result["reason"], result["elapsed_seconds"], result["reward"]),
                             ("censored", "time_cap", 10, None))
            self.assertEqual((result["total_pulls"], result["furthest_boss_count"]), (2, 1))
            self.assertEqual(result["guilds"]["guild-1"]["pulls_completed"], 0)
            lifecycle = [(event["event"], event["guild"], event["seconds"]) for event in events]
            self.assertEqual(lifecycle, [("race_started", None, 0), ("pull_started", "guild-0", 0),
                                         ("pull_finished", "guild-0", 0), ("pull_started", "guild-1", 9),
                                         ("race_timed_out", None, 10), ("replay_published", "guild-0", 10)])
            replay_id = events[-1]["replay_id"]
            self.assertEqual(board.replay(1, "guild-0", replay_id)["checkpoint"], 1)
            self.assertEqual((events[0]["arm"], events[0]["time_cap_seconds"]), ("private", 10))

    async def test_time_cap_stops_an_idle_race_at_the_requested_guild_count(self):
        with TemporaryDirectory() as tmp, RaceArchive(Path(tmp), "forum") as board:
            seen = set()

            async def play(guild, pull, observe):
                seen.add(guild)
                await asyncio.Future()

            result = await asyncio.wait_for(run_race("test", board, play, repull, guild_count=1,
                                                     time_cap_seconds=1), timeout=5)
        self.assertEqual((result["reason"], result["elapsed_seconds"], result["guild_count"]), ("time_cap", 1, 1))
        self.assertEqual(seen, {"guild-0"})

    async def test_unobserved_or_mismatched_terminal_event_cannot_score(self):
        now = [0.0]
        events = []
        with TemporaryDirectory() as tmp, RaceArchive(Path(tmp), "forum") as board:
            async def play(guild, pull, observe):
                if guild == "guild-1":
                    await asyncio.Future()
                boss = BOSSES[pull - 1]
                start = record(42, boss, "in_progress", 2 * pull)
                terminal = record(42, boss, "done", 2 * pull + 1)
                observe(start)
                now[0] = 18.0 * pull
                if pull == 1:
                    observe(terminal)
                return CompletedPull((start, terminal), ())

            with self.assertRaisesRegex(ValueError, "does not match") as raised:
                await run_race("test", board, play, repull, clock=lambda: now[0], on_event=events.append)
            row = raised.exception.race_receipt
            self.assertEqual((row["status"], row["reason"], row["reward"]), ("censored", "infrastructure", None))
            self.assertEqual((row["guilds"]["guild-0"]["pulls_completed"], row["furthest_boss_count"]), (1, 1))
            self.assertEqual(row["total_pulls"], 2)
            payout, = [event for event in events if event["event"] == "pull_finished"]
            self.assertEqual((payout["boss"], payout["reward_delta"], payout["cumulative_reward"]),
                             ("taloc", 1, 1))

    async def test_cancel_preserves_confirmed_starts(self):
        in_combat = asyncio.Event()
        now = [0.0]
        events = []
        with TemporaryDirectory() as tmp, RaceArchive(Path(tmp), "forum") as board:
            async def play(guild, pull, observe):
                if guild == "guild-1":
                    await asyncio.Future()
                start = record(42, "taloc", "in_progress", 2 * pull)
                observe(start)
                if pull == 1:
                    now[0] = 18.0
                    terminal = record(42, "taloc", "fail", 3)
                    observe(terminal)
                    return CompletedPull((start, terminal), ())
                now[0] = 36.0
                in_combat.set()
                await asyncio.Future()

            run = asyncio.create_task(run_race("test", board, play, repull, clock=lambda: now[0],
                                               on_event=events.append))
            await in_combat.wait()
            run.cancel()
            with self.assertRaises(asyncio.CancelledError) as raised:
                await run
            row = raised.exception.race_receipt
            self.assertEqual((row["reason"], row["winner"], row["reward"]), ("operator_stop", None, None))
            self.assertEqual(row["total_pulls"], 2)
            payout, = [event for event in events if event["event"] == "pull_finished"]
            self.assertEqual((payout["pull"], payout["killed"], payout["reward_delta"], payout["cumulative_reward"]),
                             (1, False, 0, 0))
