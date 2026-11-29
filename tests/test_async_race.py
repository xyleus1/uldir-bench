import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from uldir.forum import RaceArchive
from uldir.race import CompletedPull, GUILD_COUNTS, run_race, SEATS
from uldir.scoreboard import BOSSES, MARKER


def record(instance, boss, state, tick):
    return MARKER + json.dumps({"v": 1, "map": 1861, "difficulty": 16, "instance": instance,
                                "boss": boss, "state": state, "tick_ms": tick})


class AsyncRaceTests(unittest.IsolatedAsyncioTestCase):
    async def test_guilds_exchange_findings_and_repull_independently(self):
        # The scripted drivers exercise the production race controller and real msgboard.
        # B kills Taloc and starts MOTHER while A is still reviewing its very first wipe.
        a_posted, b_posted, b_pulling = asyncio.Event(), asyncio.Event(), asyncio.Event()
        now = [0.0]
        events = []
        with TemporaryDirectory() as tmp, RaceArchive(Path(tmp), "forum") as board:
            async def play(guild, pull, observe):
                if guild == "guild-1" and pull == 3:
                    observe(record(42, "mother", "in_progress", 30))
                    b_pulling.set()
                    await asyncio.Future()  # This real start counts at cutoff.
                if guild == "guild-0" and pull == 2:
                    self.assertTrue(b_pulling.is_set())
                boss = BOSSES[max(0, pull - 2)]
                reset = "not_started" if guild == "guild-0" else "fail"
                lines = (record(42, boss, "in_progress", 10 * pull),
                         record(42, boss, reset if pull == 1 else "done", 10 * pull + 1))
                observe(lines[0])
                if guild == "guild-0" and pull == 9:
                    now[0] = 90.0
                observe(lines[1])
                if guild == "guild-0" and pull == 9:
                    now[0] = 900.0  # Replay collection after G'huun dies.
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
                                                     on_event=events.append), timeout=30)
            self.assertEqual((result["winner"], result["elapsed_seconds"], result["reward"]),
                             ("guild-0", 90, -90 / 3600))
            self.assertEqual(result["total_pulls"], 12)
            self.assertEqual(result["guilds"]["guild-1"]["pulls_completed"], 2)
            self.assertEqual(result["guilds"]["guild-0"]["lockouts"]["42"], list(BOSSES))
            self.assertEqual(sum(e["event"] == "replay_published" for e in events), 11)
            announced, = [e for e in events if e["event"] == "race_won"]
            self.assertEqual((announced["guild"], announced["boss"], announced["seconds"]), ("guild-0", "ghuun", 90))

    async def test_distinct_lockouts_cannot_be_pooled_and_censored_races_have_no_reward(self):
        stop = asyncio.Event()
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

            result = await run_race("test", board, play, review, stop=stop)
            self.assertEqual((result["status"], result["winner"], result["reward"]), ("censored", None, None))
            self.assertEqual((result["total_pulls"], result["furthest_boss_count"]), (8, 4))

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

    async def test_unobserved_or_mismatched_terminal_event_cannot_score(self):
        with TemporaryDirectory() as tmp, RaceArchive(Path(tmp), "forum") as board:
            async def play(guild, pull, observe):
                start = record(42, "taloc", "in_progress", 1)
                observe(start)
                return CompletedPull((start, record(42, "taloc", "done", 2)), ())

            with self.assertRaisesRegex(ValueError, "does not match") as raised:
                await run_race("test", board, play, None)
            row = raised.exception.race_receipt
            self.assertEqual((row["status"], row["reason"], row["reward"]), ("censored", "infrastructure", None))
            self.assertEqual((row["guilds"]["guild-0"]["pulls_completed"], row["furthest_boss_count"]), (0, 0))
            self.assertGreater(row["total_pulls"], 0)

    async def test_cancel_preserves_confirmed_starts(self):
        in_combat = asyncio.Event()
        with TemporaryDirectory() as tmp, RaceArchive(Path(tmp), "forum") as board:
            async def play(guild, pull, observe):
                observe(record(42, "taloc", "in_progress", 1))
                in_combat.set()
                await asyncio.Future()

            run = asyncio.create_task(run_race("test", board, play, None))
            await in_combat.wait()
            run.cancel()
            with self.assertRaises(asyncio.CancelledError) as raised:
                await run
            row = raised.exception.race_receipt
            self.assertEqual((row["reason"], row["winner"], row["reward"]), ("operator_stop", None, None))
            self.assertGreaterEqual(row["total_pulls"], 1)
