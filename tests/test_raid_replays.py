import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from uldir.forum import RaceArchive
from uldir.scoped_board import open_reader


class RaidReplays(unittest.TestCase):
    def test_seek_page_and_cite_a_completed_pull(self):
        events = [{"elapsed_ms": 31_000, "cast": "first"}, {"elapsed_ms": 2, "cast": "start"},
                  {"elapsed_ms": 31_000, "cast": "second"}, {"elapsed_ms": 35_000, "cast": "end"}]
        with TemporaryDirectory() as directory, RaceArchive(Path(directory), "forum") as archive:
            fields = dict(boss="ghuun", instance=42, killed=False, checkpoint=7, events=events)
            ref = archive.finish_raid_pull(1, "a", 33, **fields)
            self.assertEqual(archive.finish_raid_pull(1, "a", 33, **fields), ref)
            post = archive.post(1, "b", "Compare the casts at 31 seconds", key="review", evidence=[ref])
            with open_reader(directory) as reader:
                header = reader.view(1, "b", feed="replays")["replays"][0]
                self.assertEqual((header["event_count"], header["replay_id"]), (4, ref))
                self.assertNotIn("events", header)
                self.assertEqual(reader.thread_evidence(1, "b", post)["distinct_replays"], 1)
                page = reader.replay_clip(1, "b", ref, start_ms=31_000, limit=1)
                self.assertEqual(page["guild"], "a")
                self.assertEqual([event["cast"] for event in page["events"]], ["first"])
                tail = reader.replay_clip(1, "a", ref, start_ms=31_000, after=page["next_after"])
                self.assertEqual([event["cast"] for event in tail["events"]], ["second", "end"])
                self.assertIsNone(tail["next_after"])
                self.assertEqual(reader.replay_clip(1, "b", ref, start_ms=40_000)["events"], [])
                with self.assertRaises(ValueError):
                    reader.replay_clip(1, "b", "made-up-replay")


class RaidPlayerReview(unittest.IsolatedAsyncioTestCase):
    async def test_private_review_keeps_own_evidence_and_blocks_shared_actions(self):
        from uldir_raid.players import GuildPlayers, player_instructions

        instructions = player_instructions("private")
        self.assertIn('"feed":"private"', instructions)
        self.assertIn('"action":"note"', instructions)
        self.assertNotIn('"action":"post"', instructions)
        self.assertNotIn('"action":"evidence"', instructions)

        with TemporaryDirectory() as directory, RaceArchive(directory, "private") as archive:
            fields = dict(boss="taloc", instance=2, killed=False, checkpoint=0,
                          events=[{"elapsed_ms": 42, "cast": "Taunt"}])
            own = archive.finish_raid_pull(1, "guild-0", 1, **fields)
            rival = archive.finish_raid_pull(1, "guild-1", 1, **fields)
            commands = iter([
                {"action": "search", "feed": "private"},
                {"action": "search", "feed": "replays"},
                {"action": "search", "feed": "forum"},
                {"action": "replay", "replay_id": rival, "guild": "guild-1"},
                {"action": "evidence", "thread_id": 1},
                {"action": "post", "text": "Share the pull", "evidence": [own]},
                {"action": "replay", "replay_id": own},
                {"action": "note", "text": "Try taunting earlier"},
                {"action": "ready"},
            ])
            views = []

            async def turn(payload):
                views.append(json.loads(payload))
                return SimpleNamespace(terminated=False, last_reply=json.dumps(next(commands)))

            crew = GuildPlayers("guild-0", None, [None], archive, {}, lambda record: None)
            trace = SimpleNamespace(nodes=[], id="seat")
            worker = asyncio.create_task(crew.serve(0, SimpleNamespace(turn=turn, trace=trace)))
            try:
                await asyncio.wait_for(crew.review(1, own), 5)
            finally:
                worker.cancel()
                await asyncio.gather(worker, return_exceptions=True)

            results = [view["last_action_result"] for view in views[1:]]
            self.assertEqual([row["replay_id"] for row in results[0]["rows"]], [own])
            self.assertTrue(all("action_error" in result for result in results[1:6]))
            self.assertEqual(results[6]["replay_id"], own)
            self.assertEqual(results[6]["events"], fields["events"])
            private = archive.view(1, "guild-0", feed="private")["private"]
            self.assertEqual(private[0]["text"], "Try taunting earlier")
            self.assertEqual(archive.view(1, "guild-1")["forum"], [])

    async def test_reply_at_deadline_cannot_post_or_fail_the_race(self):
        from uldir_raid.players import GuildPlayers

        for terminated in (False, True):
            with self.subTest(terminated=terminated), TemporaryDirectory() as directory:
                with RaceArchive(directory, "forum") as archive:
                    reply_ready = asyncio.Event()
                    clock = [10.0]
                    events = []

                    async def turn(payload):
                        clock[0] = 12.0
                        reply_ready.set()
                        return SimpleNamespace(terminated=terminated,
                                               last_reply='{"action":"post","text":"Too late"}')

                    crew = GuildPlayers("guild-0", None, [None], archive, {}, events.append)
                    crew.cutoff = 12.0
                    trace = SimpleNamespace(nodes=[], id="seat")
                    with patch("uldir_raid.players.monotonic", side_effect=lambda: clock[0]):
                        crew.set_phase("review")
                        worker = asyncio.create_task(crew.serve(0, SimpleNamespace(turn=turn, trace=trace)))
                        try:
                            await asyncio.wait_for(reply_ready.wait(), 5)
                            if worker.done():
                                worker.result()
                            self.assertEqual(archive.view(1, "guild-1", feed="forum")["forum"], [])
                            self.assertEqual(events, [])
                        finally:
                            worker.cancel()
                            await asyncio.gather(worker, return_exceptions=True)
