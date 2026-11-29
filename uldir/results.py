"""Paired communication-arm comparisons. The sample unit is a donor history."""

from collections import defaultdict
from math import exp, log, sqrt
from statistics import mean


def majority_error_bound(n: int, accuracy_floor: float) -> float:
    """One fixed, independent vote panel with a known lower bound on accuracy."""
    if type(n) is not int or n < 1 or not 0.5 < accuracy_floor <= 1:
        raise ValueError("expected a positive sample size and an accuracy floor above 0.5")
    return exp(-2 * n * (accuracy_floor - 0.5) ** 2)


def thread_evidence(view, thread):
    """Count cited pulls in the visible part of one thread. Reposts share their source."""
    posts = [post for post in view["forum"] if post["id"] == thread or post.get("thread_id") == thread]
    refs = {ref for post in posts for ref in post["evidence"]}
    return {"visible_posts": len(posts), "posting_guilds": len({p["guild"] for p in posts}),
            "distinct_cited_pulls": len(refs),
            "prospective_test_pulls_visible": sum(
                r["replay_id"] in refs and r.get("test_id") is not None for r in view["replays"])}


def observations(records, generation):
    """Accept the native vf-run episode JSONL as well as exported single-row observations."""
    for record in records:
        if "traces" in record:
            if not record.get("ok", True) or not record["traces"]:
                raise ValueError("incomplete native episode in evaluation input")
            rows = record["traces"][0]["info"]["uldir"]["receipt"]["rows"]
        else:
            rows = (record,)
        for row in rows:
            if row["generation"] == generation:
                yield row


def compare(rows, baseline="replay", treatment="forum") -> dict:
    """Average matched recipient contrasts within each donor, then weight donors equally."""
    if baseline == treatment:
        raise ValueError("comparison requires two different arms")
    pairs = defaultdict(dict)
    scenario = None
    for row in rows:
        if row["arm"] not in (baseline, treatment):
            continue
        # Require the caller to select one task, checkpoint, generation and budget.
        design = tuple(row[field] for field in ("scenario", "model", "generation", "pull_budget"))
        if scenario is None:
            scenario = design
        elif design != scenario:
            raise ValueError("mixed scenarios, models, generations or budgets")
        key = (row["lineage"], row["replicate"])
        if row["arm"] in pairs[key]:
            raise ValueError(f"duplicate observation for {key} and {row['arm']}")
        cap, first = row["pull_budget"], row["first_clear_pull"]
        if type(cap) is not int or cap < 1:
            raise ValueError("pull_budget must be a positive integer")
        if first is not None and (type(first) is not int or not 1 <= first <= cap):
            raise ValueError("first_clear_pull must be within budget or null")
        pairs[key][row["arm"]] = (int(first is not None), cap + 1 if first is None else first)
    if not pairs:
        raise ValueError("no matching observations")
    by_donor = defaultdict(list)
    for (lineage, replicate), arms in pairs.items():
        if set(arms) != {treatment, baseline}:
            raise ValueError(f"incomplete pair for {lineage}, {replicate}")
        c0, p0 = arms[baseline]
        c1, p1 = arms[treatment]
        by_donor[lineage].append((c1 - c0, p0 - p1))
    clear = mean(mean(v[0] for v in descendants) for descendants in by_donor.values())
    pulls = mean(mean(v[1] for v in descendants) for descendants in by_donor.values())
    # Each independent donor's mean paired clear difference is in [-1, 1].
    radius = 2 * sqrt(log(2 / 0.05) / (2 * len(by_donor)))
    return {"baseline": baseline, "treatment": treatment, "independent_histories": len(by_donor),
            "paired_recipients": len(pairs), "clear_rate_difference": clear,
            "pulls_saved": pulls, "fixed_sample_95pct_clear_difference":
                [max(-1, clear - radius), min(1, clear + radius)]}
