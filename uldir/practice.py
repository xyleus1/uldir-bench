"""Scripted transfer check on a real msgboard, with a deterministic game fixture."""

import random
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

from .relay import resolve_relay
from .results import thread_evidence


def _retry(view):
    # Deliberately keep the route in guild memory and only the response in public.
    route = next(n["text"] for n in view["private"] if n.get("text", "").startswith("route "))
    left, right = map(int, route.split()[1:])
    handle_blast = any(p["text"] == "respond after the drive charges" for p in view["forum"])
    return resolve_relay(left, right, handle_blast=handle_blast)


def practice(directory: Path | None = None, seed: int = 1) -> dict:
    from .forum import RaceArchive

    with ExitStack() as stack:
        if directory is None:
            directory = Path(stack.enter_context(TemporaryDirectory()))
        if directory.exists() and any(directory.iterdir()):
            raise ValueError("practice needs an empty output directory for a new history")
        archive = stack.enter_context(RaceArchive(directory, "forum"))
        rng = random.Random(seed)
        left = rng.randint(500, 1500)
        right = left + rng.randint(4000, 5500)
        first = resolve_relay(left, right)
        first_id = archive.finish(1, "guild-a", 1, first)
        archive.note(1, "guild-a", f"route {right} {right}", key="corrected-route")
        thread = archive.request_test(1, "guild-a", "wait for the later deposit", "change left timing only",
                                      "two deposits charge the drive", evidence=[first_id], key="timing")

        b = archive.view(1, "guild-b")
        report = next(post for post in b["forum"] if post["text"] == "wait for the later deposit")
        recording = next(p for p in b["replays"] if p["replay_id"] in report["evidence"])
        ready = max(e["ms"] for e in recording["events"] if e["event"] == "deposit")
        archive.begin(1, "guild-b", 1, test_id=thread)
        second = resolve_relay(ready, ready)
        second_id = archive.finish(1, "guild-b", 1, second)

        # Both copies of A already have B's completed replay and A's private route.
        delayed = archive.view(1, "guild-a")
        archive.post(1, "guild-b", "respond after the drive charges", evidence=[second_id],
                     key="response", reply_to=thread)
        immediate = archive.view(1, "guild-a")
        if delayed["private"] != immediate["private"] or delayed["replays"] != immediate["replays"]:
            raise RuntimeError("reply comparison changed private history or replay exposure")
        control = _retry(delayed)
        third = _retry(immediate)
        archive.finish(1, "guild-a", 2, third)
        archive.seal(1)
        successor = archive.view(2, "guild-a")
        return {
            "scenario": "relay-practice", "policy": "scripted", "seed": seed,
            "pulls": [{"guild": label, "checkpoint": result.checkpoint, "cleared": result.cleared}
                      for label, result in (("guild-a", first), ("guild-b", second), ("guild-a", third))],
            "delayed_reply_checkpoint": control.checkpoint,
            "successor_private_records": len(successor["private"]),
            "inherited_replays": len(successor["replays"]), "inherited_posts": len(successor["forum"]),
            "evidence_on_public_thread": thread_evidence(successor, thread),
        }
