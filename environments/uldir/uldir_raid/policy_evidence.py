"""Bind the native model traces to the serving workers that produced this race."""

import asyncio
from collections import Counter
import json
import os
from pathlib import Path

from uldir.policy import CONTEXT_TOKENS, MODEL, PRECISION, REVISION


IDENTITY = ("model", "served_model", "revision", "precision", "tokenizer_revision", "context_tokens",
            "adapter_version", "checkpoint_step")


async def observe_policy(ctx):
    from uldir.inference import check_inference

    base = ctx.client.base_url.rstrip("/")
    training = ctx.client.type == "train"
    # Prime's Slurm template exports these together from the same router
    # configuration. Probe every DP backend, including workers the router has
    # not yet selected. A direct local worker needs only its own address.
    workers = [base]
    if training and (os.environ.get("ADMIN_URLS") or os.environ.get("INFER_URLS")):
        routers = [url.rstrip("/") for url in os.environ.get("INFER_URLS", "").split()]
        workers = sorted({url.rstrip("/") for url in os.environ.get("ADMIN_URLS", "").split()})
        if base not in routers or not workers:
            raise ValueError("rollout route does not match Prime's inference router and workers")
    checks = await asyncio.gather(*(asyncio.to_thread(
        check_inference, url, served_model=ctx.model, training=training, exercise_tool=False,
    ) for url in workers))
    identities = [{key: row.get(key) for key in IDENTITY} for row in checks]
    identity = identities[0]
    if any(row != identity for row in identities):
        raise ValueError("inference workers disagree on the serving policy")
    if (identity["served_model"] != ctx.model or identity["model"] != MODEL
            or identity["revision"] != REVISION or identity["tokenizer_revision"] != REVISION
            or identity["precision"] != PRECISION or identity["context_tokens"] != CONTEXT_TOKENS
            or not identity["adapter_version"]):
        raise ValueError("observed policy differs from the pinned raid checkpoint")
    if training and (type(identity["checkpoint_step"]) is not int or identity["checkpoint_step"] < 0):
        raise ValueError("training server did not identify the loaded adapter step")
    capacities = [row["capacity"] for row in checks]
    return {"mode": "training" if training else "frozen", "route": base, "workers": workers,
            "capacity": capacities, **identity}


def seat_evidence(trace, snapshot):
    calls = [call for call in trace.calls if call.node is not None and call.error is None]
    config = getattr(trace.agent, "config", None)
    client = getattr(config, "client", None)
    route = getattr(client, "base_url", "").rstrip("/")
    client_type = "train" if snapshot["mode"] == "training" else "eval"
    sampled = {i for i, node in enumerate(trace.nodes) if node.sampled}
    linked = len(calls) == len(sampled) and {call.node for call in calls} == sampled
    requested = dict(Counter(call.model for call in calls if call.model))
    # TrainClient synthesizes Response.model from the request. For training
    # the independent evidence is the engine's version on each sampled token.
    returned = trace.info.get("uldir_response_models")
    version_counts = Counter()
    token_count = 0
    covered = True
    if snapshot["mode"] == "training" and linked:
        for call in calls:
            node = trace.nodes[call.node]
            length = int(node.mask.sum())
            cursor = 0
            for span in node.weight_versions or ():
                if span.start != cursor or not cursor < span.end <= length:
                    covered = False
                    break
                version_counts[span.version] += span.end - cursor
                cursor = span.end
            covered &= bool(length and cursor == length)
            token_count += length
        covered &= set(version_counts) == {str(snapshot["checkpoint_step"])}
    expected = {snapshot["served_model"]: len(calls)}
    verified = bool(calls and linked and route == snapshot["route"] and getattr(client, "type", None) == client_type
                    and requested == expected and (client_type == "train" or returned == expected) and covered)
    return {"trace": trace.id, "model_calls": len(calls), "request_models": requested,
            "route": route, "response_models": returned, "engine_step_tokens": dict(version_counts),
            "sampled_tokens_checked": token_count, "verified": verified}


def policy_receipt(roots, expected, opening, closing):
    seats = {f"{guild}/{seat}": seat_evidence(root.trace, opening)
             for (guild, seat), root in roots.items()} if opening else {}
    verified = sum(row["verified"] for row in seats.values())
    evidence = {"opening": opening, "closing": closing, "seats": seats, "expected_seats": expected,
                "verified_seats": verified}
    if (opening and opening == closing and len(seats) == expected and verified == expected
            and len({row["trace"] for row in seats.values()}) == expected):
        return {key: opening[key] for key in (*IDENTITY, "mode")}, evidence
    return None, evidence


def save_action(directory, race_id, roots, crews, policy):
    """Keep one exact decision whose cast also appeared in the encounter replay."""
    from verifiers.v1.clients.train import tool_to_wire
    from verifiers.v1.dialects.chat import message_to_wire

    for guild, crew in crews.items():
        sample = crew.confirmed_action
        if sample is None or "replay_id" not in sample:
            continue
        trace = roots[guild, sample["seat"]].trace
        node = trace.nodes[sample["node"]]
        path = []
        parent = node.parent
        while parent is not None:
            ancestor = trace.nodes[parent]
            path.append(ancestor)
            parent = ancestor.parent
        path.reverse()
        record = {"race_id": race_id, "guild": guild, "trace": trace.id, **sample, **policy,
                  "messages": [message_to_wire(p.message) for p in path],
                  "tools": [tool_to_wire(t) for t in (path or [node])[0].tools],
                  "completion": message_to_wire(node.message)}
        if policy["mode"] == "training":
            # A node adds the generation prompt followed by a contiguous sampled
            # completion. The physical parent path is what vLLM actually saw.
            positions = node.mask.nonzero()[0]
            if not len(positions) or positions[-1] - positions[0] + 1 != len(positions):
                continue
            history = [int(t) for p in path for t in p.token_ids]
            record["prompt_token_ids"] = history + node.token_ids[:positions[0]].tolist()
            record["action_token_ids"] = node.token_ids[positions[0]:positions[-1] + 1].tolist()
            if not record["prompt_token_ids"]:
                continue
        dest = Path(directory) / "raid-action.json"
        with os.fdopen(os.open(dest, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w", encoding="utf-8") as stream:
            json.dump(record, stream, allow_nan=False)
        return dest.name
