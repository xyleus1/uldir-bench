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
    cited_replays = {ref for post in posts for ref in post["evidence"]}
    return {"visible_posts": len(posts), "posting_guilds": len({p["guild"] for p in posts}),
            "distinct_cited_pulls": len(cited_replays),
            "prospective_test_pulls_visible": sum(
                replay["replay_id"] in cited_replays and replay.get("test_id") is not None
                for replay in view["replays"])}


def observations(records, generation):
    """Accept the native vf-run episode JSONL as well as exported single-row observations."""
    for record in records:
        if "traces" in record:
            if not record.get("ok", True) or not record["traces"]:
                raise ValueError("incomplete native episode in evaluation input")
            traces = record["traces"]
            receipt = traces[0]["info"]["uldir"]["receipt"]
            rows = receipt["rows"]
            generation_traces = (trace for trace in traces if trace["info"]["uldir"].get("generation") == generation)
            calls = [call for trace in generation_traces for call in trace.get("calls", [])]
            # Verifiers separates cache hits from prompt_tokens. Each provider call counts once.
            tokens = None
            if calls and all(call.get("usage") for call in calls):
                tokens = sum(c["usage"]["prompt_tokens"] + (c["usage"].get("cached_input_tokens") or 0)
                             + c["usage"]["completion_tokens"] for c in calls)
            # The first two condition fields identify the fixture and its communication arm.
            protocol = receipt.get("condition", [])[2:]
            rows = (dict(row, provider_tokens=tokens, protocol=protocol) for row in rows)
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
    totals = {arm: {"races": 0, "clears": 0, "provider_tokens": 0, "races_with_token_usage": 0,
                    "fastest_clear_seconds": None, "best_checkpoint": None}
              for arm in (baseline, treatment)}
    scenario = None
    for row in rows:
        arm = row["arm"]
        if arm not in (baseline, treatment):
            continue
        # Require the caller to select one task, checkpoint, generation and budget.
        design = tuple(row[field] for field in ("scenario", "model", "generation", "pull_budget")) + (
            tuple(row.get("protocol", ())),)
        if scenario is None:
            scenario = design
        elif design != scenario:
            raise ValueError("mixed scenarios, models, generations, rosters, rewards or budgets")
        key = (row["lineage"], row["replicate"])
        if arm in pairs[key]:
            raise ValueError(f"duplicate observation for {key} and {arm}")
        cap, first = row["pull_budget"], row["first_clear_pull"]
        if type(cap) is not int or cap < 1:
            raise ValueError("pull_budget must be a positive integer")
        if first is not None and (type(first) is not int or not 1 <= first <= cap):
            raise ValueError("first_clear_pull must be within budget or null")
        pairs[key][arm] = (int(first is not None), cap + 1 if first is None else first)
        counts = totals[arm]
        counts["races"] += 1
        counts["clears"] += first is not None
        if row.get("provider_tokens") is not None:
            counts["races_with_token_usage"] += 1
            counts["provider_tokens"] += row["provider_tokens"]
        elapsed = row.get("first_clear_seconds")
        if first is not None and elapsed is not None:
            previous = counts["fastest_clear_seconds"]
            counts["fastest_clear_seconds"] = elapsed if previous is None else min(previous, elapsed)
        checkpoint = row.get("best_checkpoint")
        if checkpoint is not None:
            previous = counts["best_checkpoint"]
            counts["best_checkpoint"] = checkpoint if previous is None else max(previous, checkpoint)
    if not pairs:
        raise ValueError("no matching observations")
    by_donor = defaultdict(list)
    for (lineage, replicate), arms in pairs.items():
        if set(arms) != {treatment, baseline}:
            raise ValueError(f"incomplete pair for {lineage}, {replicate}")
        baseline_clear, baseline_pulls = arms[baseline]
        treatment_clear, treatment_pulls = arms[treatment]
        by_donor[lineage].append((treatment_clear - baseline_clear, baseline_pulls - treatment_pulls))
    clear_difference = mean(mean(clear for clear, _ in descendants) for descendants in by_donor.values())
    pulls_saved = mean(mean(pulls for _, pulls in descendants) for descendants in by_donor.values())
    # Each independent donor's mean paired clear difference is in [-1, 1].
    radius = 2 * sqrt(log(2 / 0.05) / (2 * len(by_donor)))
    for counts in totals.values():
        if counts["races_with_token_usage"] != counts["races"]:
            counts["provider_tokens"] = None
    return {"baseline": baseline, "treatment": treatment, "observed_totals": totals,
            "independent_histories": len(by_donor),
            "paired_recipients": len(pairs), "clear_rate_difference": clear_difference,
            "pulls_saved": pulls_saved, "fixed_sample_95pct_clear_difference":
                [max(-1, clear_difference - radius), min(1, clear_difference + radius)]}
