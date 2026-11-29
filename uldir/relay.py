"""Small relay protocol fixture. The BfA server owns real raid outcomes."""

from dataclasses import dataclass


@dataclass(frozen=True)
class RelayResult:
    checkpoint: int
    events: tuple[dict, ...]

    @property
    def cleared(self) -> bool:
        return self.checkpoint == 2


def resolve_relay(left_ms: int | None, right_ms: int | None, *, handle_blast: bool = False) -> RelayResult:
    """Score one deposit per lane, then a synthetic post-charge response."""
    if type(handle_blast) is not bool:
        raise ValueError("handle_blast must be boolean")
    events = []
    for lane, stamp in (("left", left_ms), ("right", right_ms)):
        if stamp is None:
            continue
        if type(stamp) is not int or stamp < 0:
            raise ValueError("deposit times must be nonnegative integer milliseconds")
        events.append({"event": "deposit", "lane": lane, "ms": stamp})
    events.sort(key=lambda event: event["ms"])
    charged = len(events) == 2 and events[1]["ms"] - events[0]["ms"] <= 3000
    if charged:
        events.append({"event": "drive_charged"})
    cleared = charged and handle_blast
    events.append({"event": "practice_complete" if cleared else "wipe"})
    return RelayResult(int(charged) + int(cleared), tuple(events))
