"""Read one live-race receipt and its append-only event log."""

from bisect import bisect_left, bisect_right
from collections import defaultdict
import json
from pathlib import Path

from .scoreboard import BOSSES


class _Coverage:
    """Keep disjoint intervals while streaming overlapping guilds and seats."""

    def __init__(self):
        self.spans = []

    def add(self, start, end):
        if end <= start:
            return
        first = bisect_left(self.spans, (start,))
        if first and self.spans[first - 1][1] >= start:
            first -= 1
        last = bisect_right(self.spans, (end, float("inf")))
        if first < last:
            start = min(start, self.spans[first][0])
            end = max(end, self.spans[last - 1][1])
        self.spans[first:last] = [(start, end)]

    def seconds(self):
        return sum(end - start for start, end in self.spans)


def race_report(directory):
    """Report one independent race; overlapping reviews consume swarm wall time once."""
    directory = Path(directory)
    receipt_path, log = directory / "result.json", directory / "events.jsonl"
    if not receipt_path.is_file() and not log.is_file() and not (directory / "board").is_dir():
        raise ValueError(f"no recorded Uldir race in {directory}")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8")) if receipt_path.is_file() else {}
    status = receipt.get("status", "unfinalized")
    winner = receipt.get("winner") if status == "cleared" else None
    if status == "cleared":
        lockouts = receipt["guilds"][winner]["lockouts"]
        if not any(set(kills) == set(BOSSES) for kills in lockouts.values()):
            raise ValueError("winning guild's receipt contains no eight-boss lockout")

    elapsed = receipt.get("elapsed_seconds")
    scale = receipt.get("scale")
    observed_to, origin = 0.0, None
    active = {}
    review, decisions = _Coverage(), _Coverage()
    # Wall time with a fresh artifact in the model request measures exposure.
    # The clock cannot establish whether a player understood or acted on it.
    inputs = {name: _Coverage() for name in ("own_replay", "other_replay", "forum")}
    any_input, input_log = _Coverage(), False
    guild_seconds = 0.0
    artifact_actions = {"post": 0, "search": 0, "replay": 0, "evidence": 0}
    opened, completed = set(), defaultdict(set)
    confirmed_pulls = 0
    if log.is_file():
        with log.open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    if status == "unfinalized" and not line.endswith("\n"):
                        break  # A writer can stop halfway through its final row.
                    raise
                kind = event["event"]
                at = event.get("seconds")
                if at is not None:
                    if origin is None and "absolute_monotonic" in event:
                        origin = event["absolute_monotonic"] - at
                    observed_to = max(observed_to, at)
                key = event.get("guild"), event.get("pull")
                if kind == "race_started":
                    scale = event["scale"]
                    input_log = event.get("review_observation_version") == 1
                elif kind == "pull_started":
                    confirmed_pulls += 1
                elif kind == "pull_finished" and event["killed"]:
                    completed[key[0], event["instance"]].add(event["boss"])
                elif kind == "review_started":
                    active[key] = at
                elif kind == "review_finished":
                    start = active.pop(key)
                    end = min(at, elapsed) if elapsed is not None else at
                    guild_seconds += max(0, end - start)
                    review.add(start, end)
                elif kind == "review_observation":
                    input_log = True
                    start, end = event["decision_started"], event["finished"]
                    if origin is not None:
                        observed_to = max(observed_to, end - origin)
                        start = max(start, origin)
                        if elapsed is not None:
                            end = min(end, origin + elapsed)
                    source = event["source_kind"]
                    if event["phase"] == "review" and source in inputs:
                        inputs[source].add(start, end)
                        any_input.add(start, end)
                elif kind == "seat_action":
                    if origin is not None:
                        observed_to = max(observed_to, event["finished"] - origin)
                    action = event["action"]
                    if (event["phase"] != "review" or action not in artifact_actions or event.get("action_error")
                            or event.get("applied_before_clear") is False):
                        continue
                    artifact_actions[action] += 1
                    if action == "replay":
                        opened.add(event["replay_id"])
                    start, end = event["decision_started"], event["finished"]
                    if origin is not None and elapsed is not None:
                        end = min(end, origin + elapsed)
                    decisions.add(start, end)

    horizon = observed_to if elapsed is None else elapsed
    for start in active.values():
        review.add(start, horizon)
        guild_seconds += max(0, horizon - start)
    has_log = log.is_file()
    return {
        "race_id": receipt.get("race_id", directory.name), "scale": scale, "status": status,
        "models": receipt.get("models"), "opening_snapshot": receipt.get("opening_snapshot"),
        "usage": receipt.get("usage"),
        "realm_ticks": receipt.get("realm_ticks"),
        "host_samples": "host.jsonl" if (directory / "host.jsonl").is_file() else None,
        "reason": receipt.get("reason") if receipt else "no_terminal_receipt",
        "verified_clear": winner is not None, "winner": winner, "reward": receipt.get("reward"),
        "elapsed_seconds": elapsed, "observed_seconds": horizon if has_log else elapsed,
        "total_pulls": receipt.get("total_pulls", confirmed_pulls if has_log else None),
        "furthest_boss_count": receipt.get("furthest_boss_count",
                                           max(map(len, completed.values()), default=0) if has_log else None),
        "review_actions": artifact_actions if has_log else None,
        "distinct_replays_opened": len(opened) if has_log else None,
        "review_phase_guild_seconds": guild_seconds if has_log else None,
        "review_phase_wall_seconds": review.seconds() if has_log else None,
        "review_input_wall_seconds": ({"any": any_input.seconds(), **{k: v.seconds() for k, v in inputs.items()}}
                                      if input_log else None),
        "artifact_decision_wall_seconds": decisions.seconds() if has_log else None, "event_log_present": has_log,
    }
