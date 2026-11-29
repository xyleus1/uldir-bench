import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from uldir.handoff import handoff


class HandoffTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.events = []
        def add(kind, guild, pull, **fields):
            self.events.append(dict(event=kind, guild=guild, pull=pull, **fields))

        def exposure(guild, pull, owner, replay):
            add("review_observation", guild, pull, phase="review", source_kind="other_replay",
                source_guild=owner, source_ids=[replay], decision_started=10, finished=11)

        add("pull_finished", "a", 1, killed=False)
        add("replay_published", "a", 1, replay_id="a1")
        add("seat_action", "a", 1, action="note", phase="review", applied_before_clear=True, message_id=9)
        exposure("b", 1, "a", "a1")
        add("pull_started", "b", 2)
        add("pull_finished", "b", 2, killed=False)
        add("replay_published", "b", 2, replay_id="b2")
        exposure("a", 2, "b", "b2")
        add("review_observation", "a", 2, phase="review", source_kind="private", source_ids=[9],
            decision_started=20, finished=21)
        add("pull_started", "a", 3)

    def evaluate(self):
        (self.root / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in self.events))
        return handoff(self.root)

    def test_observable_return_trip(self):
        receipt = self.evaluate()
        self.assertEqual((receipt["first_replay"], receipt["return_replay"], receipt["donor_retry"]),
                         ("a1", "b2", 3))
        self.assertEqual(receipt["private_memory"]["note_id"], 9)

    def test_secondhand_claim_is_insufficient(self):
        self.events[3]["source_kind"] = "forum"
        self.assertEqual(self.evaluate()["status"], "not_observed")

    def test_wrong_author_and_unread_note_do_not_qualify(self):
        self.events[2]["guild"] = "b"
        self.assertEqual(self.evaluate()["status"], "not_observed")
        self.events[2]["guild"] = "a"
        self.events[-2]["source_ids"] = [99]
        self.assertEqual(self.evaluate()["status"], "not_observed")
