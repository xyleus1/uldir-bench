from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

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
