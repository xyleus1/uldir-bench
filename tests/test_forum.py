from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from msgboard.client import BoardError
from uldir.forum import RaceArchive
from uldir.relay import resolve_relay
from uldir.scoped_board import open_reader


class RaceArchiveTests(unittest.TestCase):
    def test_full_thread_counts_distinct_runs_across_pulls_and_seals(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            with RaceArchive(base / "race", "forum") as board:
                with open_reader(board.path) as reader:
                    with self.assertRaisesRegex(ValueError, "unknown visible forum thread"):
                        reader.thread_evidence(1, "new", 1)
                original = board.finish(1, "first", 1, resolve_relay(0, 5000))
                root = board.post(1, "first", "late runner", evidence=[original], key="root")
                reply = root
                for i in range(39):
                    reply = board.post(1, f"reader-{i}", "same replay", key="reply",
                                       evidence=[original], reply_to=reply)
                board.post(1, "first", "unrelated thread", key="other", evidence=[original])
                counts = {"thread_id": root, "posts": 40, "citations": 40, "distinct_replays": 1}
                with open_reader(board.path) as reader:
                    self.assertEqual(reader.thread_evidence(1, "new", root), counts)
                    with self.assertRaisesRegex(ValueError, "unknown visible forum thread"):
                        reader.thread_evidence(1, "new", reply)
                board.seal(1)
                donor = board.export_public(1, base / "prefix.sqlite")
                second = board.finish(2, "tester", 1, resolve_relay(0, 100))
                board.post(2, "tester", "reran it", key="changed", evidence=[original, second], reply_to=root)
                future = board.post(2, "tester", "new idea", key="future")
                with open_reader(board.path) as reader:
                    self.assertEqual(reader.thread_evidence(1, "new", root), counts)
                    with self.assertRaisesRegex(ValueError, "unknown visible forum thread"):
                        reader.thread_evidence(1, "new", future)
                    self.assertEqual(reader.thread_evidence(2, "new", root),
                                     dict(counts, posts=41, citations=42, distinct_replays=2))
                self.assertFalse(board.has_public_finding(1, future))
                self.assertTrue(board.has_public_finding(2, reply))
            for arm in ("private", "replay", "forum"):
                with RaceArchive(base / arm, arm, donor=donor) as fork:
                    with open_reader(fork.path) as reader:
                        if arm == "forum":
                            self.assertEqual(reader.thread_evidence(2, "new", root), counts)
                        else:
                            with self.assertRaisesRegex(ValueError, "unknown visible forum thread"):
                                reader.thread_evidence(2, "new", root)

    def test_scoped_reader_searches_past_first_page_and_resolves_only_visible_evidence(self):
        with TemporaryDirectory() as tmp:
            for arm in ("private", "replay", "forum"):
                path = Path(tmp) / arm
                with RaceArchive(path, arm) as live:
                    live.note(1, "a", "amber first", key="a0")
                    live.note(1, "b", "amber secret", key="b0")
                    hidden = live.finish(1, "b", 1, resolve_relay(100, 500))
                    for i in range(13):
                        live.note(1, "a", f"fresh {i}", key=str(i))
                    old_test = None
                    if arm == "forum":
                        old_test = live.request_test(1, "b", "amber socket", "wait", "charged", key="probe")
                        for i in range(13):
                            live.post(1, "b", f"newer {i}", key=str(i))
                        self.assertTrue(live.has_public_test(1, old_test))
                    with open_reader(path) as reader:
                        latest = reader.view(1, "a", feed="private")["private"]
                        self.assertEqual(len(latest), 12)
                        older = reader.view(1, "a", query="amber", before=latest[-1]["id"], feed="private")
                        self.assertEqual([r["text"] for r in older["private"]], ["amber first"])
                        hits = reader.view(1, "a", query="amber", feed="forum")["forum"]
                        self.assertEqual([r["id"] for r in hits], [old_test] if arm == "forum" else [])
                        if arm == "private":
                            with self.assertRaises(ValueError):
                                reader.replay(1, "a", hidden)
                        else:
                            self.assertEqual(reader.replay(1, "a", hidden)["guild"], "b")
                    self.assertFalse(live.has_public_test(1, 99999))

    def test_portable_frozen_donor_projects_arms_and_preserves_citations(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            donor = base / "donor.sqlite"
            with RaceArchive(base / "original", "forum") as source:
                source.note(1, "same", "private-sentinel", key="private")
                source.begin(1, "unfinished-sentinel", 0)
                original = source.finish(1, "same", 1, resolve_relay(0, 3000))
                request = source.request_test(1, "same", "timing", "wait", "charge",
                                              key="first", evidence=[original])
                reply = source.post(1, "peer", "public finding", key="report", reply_to=request)
                with self.assertRaises(ValueError):
                    source.export_public(1, donor)
                source.seal(1)
                future = source.finish(2, "same", 1, resolve_relay(None, None))
                source.post(2, "future-sentinel", "future-sentinel", key="future")
                source.export_public(1, donor)
                secret = (source.path / "operator.token").read_bytes().strip()
            content = donor.read_bytes()
            for sentinel in (b"private-sentinel", b"unfinished-sentinel", b"future-sentinel", secret):
                self.assertNotIn(sentinel, content)
            with closing(sqlite3.connect(donor)) as db:
                self.assertEqual({r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")},
                                 {"snapshot", "public_messages"})
            siblings = []
            for name, arm in (("a", "forum"), ("b", "forum"), ("replay", "replay"), ("private", "private")):
                with RaceArchive(base / name, arm, donor=donor) as fork:
                    self.assertEqual(fork.first_generation, 2)
                    view = fork.view(2, "same")
                    self.assertFalse(view["private"])
                    self.assertEqual(bool(view["replays"]), arm != "private")
                    self.assertEqual(bool(view["forum"]), arm == "forum")
                    with self.assertRaises(ValueError):
                        fork.replay(2, "same", future)
                    if arm != "private":
                        self.assertEqual(fork.replay(2, "same", original)["checkpoint"], 1)
                    else:
                        with self.assertRaises(ValueError):
                            fork.replay(2, "same", original)
                    if arm == "forum":
                        self.assertEqual(view["forum"][0]["id"], reply)
                        self.assertEqual(view["forum"][0]["reply_to"], request)
                        fork.begin(2, "same", 0, test_id=request)
                        siblings.append(fork.finish(2, "same", 0, resolve_relay(0, 5)))
                        fork.post(2, "same", "tested", key="test", evidence=[original], reply_to=request)
                        self.assertEqual(len(fork.view(2, "same", query="public finding")["forum"]), 1)
                with RaceArchive(base / name, arm, donor=donor) as resumed:
                    self.assertEqual(resumed.first_generation, 2)
            self.assertNotEqual(siblings[0], siblings[1])
            with RaceArchive(base / "a", "forum") as branch:
                with self.assertRaises(ValueError):
                    branch.replay(2, "same", siblings[1])
                branch.seal(2)
                descendant = branch.export_public(2, base / "second.sqlite")
            with RaceArchive(base / "grandchild", "forum", donor=descendant) as branch:
                self.assertEqual(branch.first_generation, 3)
                self.assertEqual(branch.replay(3, "same", original)["checkpoint"], 1)
                self.assertEqual(branch.replay(3, "same", siblings[0])["test_id"], request)
                self.assertEqual(len(branch.view(3, "same")["private"]), 0)

    def test_prospective_evidence_and_retrospective_replies(self):
        with TemporaryDirectory() as tmp, RaceArchive(tmp, "forum") as board:
            root = board.post(1, "red", "right carrier keeps missing", key="observation")
            request = board.request_test(1, "red", "runners arrive too far apart",
                                         "wait for both ready calls", "two deposits charge",
                                         key="plan", reply_to=root)
            start = board.begin(1, "blue", 2, test_id=request)
            self.assertGreater(start, request)
            self.assertEqual(board.begin(1, "blue", 2, test_id=request), start)
            self.assertFalse(board.view(1, "red")["replays"])
            with self.assertRaises(BoardError):
                board.begin(1, "blue", 2)
            replay_id = board.finish(1, "blue", 2, resolve_relay(1, 100))
            board.post(1, "blue", "charged", key="observed", evidence=[replay_id], reply_to=request)
            observed = board.view(1, "red")
            self.assertEqual(observed["replays"][0]["test_id"], request)
            self.assertEqual(observed["replays"][0]["start_id"], start)
            self.assertEqual(observed["forum"][0]["reply_to"], request)
            self.assertEqual(observed["forum"][0]["thread_id"], root)
            self.assertEqual(observed["forum"][1]["prediction"], "two deposits charge")
            board.finish(1, "blue", 3, resolve_relay(1, 90))
            with self.assertRaises(ValueError):
                board.begin(1, "blue", 3, test_id=request)
            with self.assertRaises(ValueError):
                board.begin(1, "blue", 4, test_id=root)

    def test_three_arms_and_generation_boundary(self):
        for arm in ("private", "replay", "forum"):
            with self.subTest(arm=arm), TemporaryDirectory() as tmp:
                with RaceArchive(Path(tmp), arm) as board:
                    board.note(1, "red", "my failed route", key="p1")
                    result = resolve_relay(1000, 2700)
                    replay = board.finish(1, "red", 1, result)
                    self.assertEqual(board.finish(1, "red", 1, result), replay)
                    if arm == "forum":
                        board.post(1, "red", "wait at socket", key="p1", evidence=[replay, replay])
                        self.assertEqual(board.view(1, "blue")["forum"][0]["evidence"], [replay])
                    else:
                        with self.assertRaises(PermissionError):
                            board.post(1, "red", "wait at socket", key="p1")
                    self.assertEqual([x["kind"] for x in board.view(1, "red")["private"]], ["replay", "note"])
                    other = board.view(1, "blue")
                    self.assertEqual(other["private"], [])
                    self.assertEqual([r["replay_id"] for r in other["replays"]], [] if arm == "private" else [replay])
                    self.assertEqual(board.seal(1), board.seal(1))
                    with self.assertRaises(ValueError):
                        board.note(1, "red", "late", key="late")
                with RaceArchive(Path(tmp), arm) as board:
                    view = board.view(2, "red")
                    self.assertEqual(view["private"], [])
                    self.assertEqual([r["replay_id"] for r in view["replays"]], [] if arm == "private" else [replay])
                    self.assertEqual(len(view["forum"]), int(arm == "forum"))
                    board.finish(2, "blue", 0, resolve_relay(None, None))
                    self.assertNotIn(2, [r["generation"] for r in board.view(1, "red")["replays"]])
                with self.assertRaises(ValueError), RaceArchive(Path(tmp), "private" if arm == "forum" else "forum"):
                    pass

    def test_native_fts_evidence_and_idempotent_concurrency(self):
        with TemporaryDirectory() as tmp, RaceArchive(tmp, "forum") as board:
            result = resolve_relay(100, 200, handle_blast=True)
            with ThreadPoolExecutor(max_workers=3) as pool:
                replays = list(pool.map(lambda _: board.finish(0, "blue", 0, result), range(3)))
            self.assertEqual(len(set(replays)), 1)
            with self.assertRaises(BoardError):
                board.finish(0, "blue", 0, resolve_relay(None, None))
            for ref in ("missing", replays[0].split(":")[0] + ":99", "anotherhistory:1"):
                with self.assertRaises(ValueError):
                    board.post(0, "red", "claim", evidence=[ref], key="x")
            board.post(0, "red", "clock it", key="x", evidence=replays[:1])
            board.post(0, "red", "clock it", key="x", evidence=replays[:1])
            board.post(0, "red", "a separate clock", key="y")
            board.note(0, "blue", "clock secret", key="x")
            view = board.view(0, "red", query="clock", limit=1)
            self.assertEqual(view["private"], [])
            self.assertEqual(view["forum"][0]["text"], "a separate clock")
            older = board.view(0, "red", query="clock", before=view["forum"][0]["id"])
            self.assertEqual([x["text"] for x in older["forum"]], ["clock it"])
            by_cursor = board.view(0, "red", before=view["forum"][0]["id"])
            self.assertEqual([x["id"] for x in by_cursor["forum"]], [older["forum"][0]["id"]])
            replay = board.view(0, "red")["replays"][0]
            self.assertEqual((replay["cleared"], replay["checkpoint"], replay["events"]),
                             (True, 2, list(result.events)))
            with self.assertRaises(ValueError):
                board.view(2, "red")


if __name__ == "__main__":
    unittest.main()
