"""Read the encounter-state events emitted by the patched, isolated BfA realm."""

from collections import defaultdict
import json


BOSSES = ("taloc", "mother", "fetid_devourer", "zekvoz", "vectis", "zul", "mythrax", "ghuun")
MARKER = "ULDIR_EVENT "


def score_realm(lines) -> dict:
    """Score a fresh realm log. Separate lockouts never contribute to one clear."""
    states = defaultdict(dict)
    pulls = 0
    events = 0
    seen = set()
    for number, line in enumerate(lines, start=1):
        if not line.startswith(MARKER):
            continue
        try:
            event = json.loads(line[len(MARKER):])
            if (event["v"], event["map"], event["difficulty"]) != (1, 1861, 16):
                raise ValueError("unexpected event version, map or difficulty")
            instance, boss, state, tick = (event[k] for k in ("instance", "boss", "state", "tick_ms"))
            if type(instance) is not int or instance <= 0 or type(tick) is not int or not 0 <= tick < 2**32:
                raise ValueError("invalid instance or tick")
            if boss not in BOSSES or state not in ("in_progress", "fail", "done", "not_started"):
                raise ValueError("unknown encounter or state")
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid realm event on line {number}: {exc}") from exc
        identity = (instance, boss, state, tick)
        if identity in seen:
            continue
        seen.add(identity)
        old = states[instance].get(boss, "not_started")
        if state == "done" and old not in ("in_progress", "done"):
            raise ValueError(f"kill without an observed pull on line {number}")
        if old == "done" and state != "done":
            raise ValueError(f"completed lockout changed on line {number}")
        pulls += int(state == "in_progress" and old != "in_progress")
        states[instance][boss] = state
        events += 1
    progress = {str(i): [boss for boss in BOSSES if values.get(boss) == "done"]
                for i, values in states.items()}
    best = max((len(kills) for kills in progress.values()), default=0)
    return {"scenario": "mythic-uldir", "events": events, "pulls_started": pulls,
            "lockouts": progress, "furthest_boss_count": best, "cleared": best == len(BOSSES)}
