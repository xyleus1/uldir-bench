"""Server outcomes, two-generation returns and race-level baselines."""

from math import fsum, isfinite


def race_reward(cleared: bool, elapsed: float, tau: float, beta: float = 0.0) -> float:
    """Score a finished race. Elapsed and tau must use the same clock and units."""
    if type(cleared) is not bool:
        raise ValueError("cleared must be a server-confirmed boolean")
    if not isfinite(elapsed) or elapsed < 0 or not isfinite(tau) or tau <= 0:
        raise ValueError("elapsed must be finite and nonnegative, tau finite and positive")
    if beta not in (0.0, 0.1):
        raise ValueError("the registered beta arms are 0.0 and 0.1")
    return 1.0 + beta / (1.0 + elapsed / tau) if cleared else -1.0


def generation_returns(rewards, credit="lineage") -> tuple[float, float]:
    """One chain, equal weight per generation. Guild credit takes own-guild outcomes."""
    if credit not in ("guild", "race", "lineage"):
        raise ValueError(f"unknown credit arm {credit!r}")
    r1, r2 = rewards
    if not isfinite(r1) or not isfinite(r2):
        raise ValueError("both generation rewards must be finite")
    return ((r1 + r2) / 2 if credit == "lineage" else r1 / 2, r2 / 2)


def leave_one_out(returns):
    """Center two-generation returns on other independent matched chains."""
    pairs = list(returns)
    if len(pairs) < 2:
        raise ValueError("leave-one-out credit requires at least two independent chains")
    if any(len(pair) != 2 or not all(isfinite(x) for x in pair) for pair in pairs):
        raise ValueError("each chain needs two finite returns")
    totals = tuple(map(fsum, zip(*pairs, strict=True)))
    other_chains = len(pairs) - 1
    return [
        tuple(value - (total - value) / other_chains for value, total in zip(pair, totals, strict=True))
        for pair in pairs
    ]


def practice_finish_seconds(wave_start, decision_seconds, left_ms, right_ms):
    """Practice clock. A missing socket waits through the last legal deposit."""
    game_ms = 129_000 if left_ms is None or right_ms is None else max(left_ms, right_ms)
    return wave_start + decision_seconds + game_ms / 1000


