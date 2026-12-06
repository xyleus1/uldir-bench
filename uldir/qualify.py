"""Check a Prime optimizer update against an observed raid action and frozen policies."""

from hashlib import sha256
import json
import math

from . import inference
from .policy import ADAPTER_VERSION, CONTEXT_TOKENS, MODEL, PRECISION, REVISION, adapter_alias


def paired_reports(directories):
    """Compare frozen races with matched recorded settings, including censored outcomes."""
    from .race_report import race_report
    if len(directories) != 2:
        raise ValueError("supply the base race directory followed by the adapter race directory")
    receipts = [json.loads((d / "result.json").read_text(encoding="utf-8")) for d in directories]
    before, after = receipts
    if before["race_id"] == after["race_id"]:
        raise ValueError("expected two separate race histories")
    for key in ("scale", "opening_snapshot", "references", "controls"):
        if not before.get(key) or before[key] != after.get(key):
            raise ValueError(f"races have missing or different {key}")
    base, tuned = [r.get("policy") or {} for r in receipts]
    for policy in (base, tuned):
        if (policy.get("mode"), policy.get("model"), policy.get("revision"), policy.get("precision")) != (
                "frozen", MODEL, REVISION, PRECISION):
            raise ValueError("races need verified flagship identities")
    version = tuned.get("adapter_version")
    if (base.get("served_model") != MODEL or base.get("adapter_version") != "base"
            or not isinstance(version, str) or not ADAPTER_VERSION.fullmatch(version)
            or tuned.get("served_model") != adapter_alias(version)):
        raise ValueError("expected the frozen base and a content-addressed frozen adapter")
    reports = [race_report(d) for d in directories]
    return {"controls": before["controls"], "opening_snapshot": before["opening_snapshot"],
            "base": reports[0], "adapter": reports[1]}


def _score(url, model, prefix, action):
    ids = prefix + action
    payload = dict(model=model, prompt=ids, max_tokens=1, temperature=0, prompt_logprobs=1,
                   return_token_ids=True, add_special_tokens=False, stream=False)
    body = inference.request_json(url.rstrip("/") + "/completions", payload, timeout=300)
    choice, = body["choices"]
    if body["model"] != model or choice.get("prompt_token_ids") != ids:
        raise ValueError("vLLM did not score the requested model and exact saved token sequence")
    rows = choice.get("prompt_logprobs")
    if not isinstance(rows, list) or len(rows) != len(ids):
        raise ValueError("incomplete prompt log probabilities")
    scores = []
    for token, row in zip(action, rows[len(prefix):], strict=True):
        score = (row or {}).get(str(token), {}).get("logprob")
        if type(score) not in (float, int) or not math.isfinite(score) or score > 0:
            raise ValueError("missing or invalid teacher-forced action log probability")
        scores.append(score)
    return scores


def _effect(base, trained):
    # Compare each token against its own repeatability on the same engine.
    best_margin, max_noise = -math.inf, 0.0
    for base_first, base_repeat, adapter_first, adapter_repeat in zip(*base, *trained, strict=True):
        noise = max(abs(base_first - base_repeat), abs(adapter_first - adapter_repeat))
        base_above_adapter = min(base_first, base_repeat) - max(adapter_first, adapter_repeat)
        adapter_above_base = min(adapter_first, adapter_repeat) - max(base_first, base_repeat)
        gap = max(base_above_adapter, adapter_above_base)
        best_margin = max(best_margin, gap - noise)
        max_noise = max(max_noise, noise)
    if best_margin <= 1e-5:
        raise ValueError("adapter action log probabilities did not change beyond observed repeat variation")
    return {"action_tokens": len(base[0]), "max_repeat_variation": max_noise,
            "largest_gap_above_repeat_variation": best_margin,
            "base_sequence_logprob": sum(map(sum, base)) / 2,
            "adapter_sequence_logprob": sum(map(sum, trained)) / 2}


def _broadcast(run, step):
    from .vllm_identity import adapter_version
    if step < 1:
        raise ValueError("expected a post-optimizer step")
    name = f"step_{step}"
    ckpt = run / "checkpoints" / name / "trainer"
    broadcast = run / "broadcasts" / name
    if not (ckpt / ".metadata").is_file() or not (broadcast / ".finished").is_file():
        raise ValueError(f"missing committed trainer checkpoint or broadcast for {name}")
    try:
        import torch
        from safetensors import safe_open
        from torch.distributed.checkpoint import FileSystemReader
    except ImportError as exc:
        raise ValueError("run qualify-policy in the installed Prime training environment") from exc
    keys = FileSystemReader(ckpt).read_metadata().state_dict_metadata
    if not any(k.startswith("app.optimizers.state.") for k in keys):
        raise ValueError("checkpoint has no recorded optimizer state")
    previous = run / "broadcasts" / f"step_{step - 1}"
    if not (previous / ".finished").is_file():
        raise ValueError("retain the preceding finished broadcast for the adapter comparison")
    with (safe_open(previous / "adapter_model.safetensors", framework="pt") as old,
          safe_open(broadcast / "adapter_model.safetensors", framework="pt") as new):
        if set(old.keys()) != set(new.keys()):
            raise ValueError("adapter parameter sets differ")
        changed = False
        for key in old.keys():
            a, b = old.get_tensor(key), new.get_tensor(key)
            if a.size() != b.size() or a.dtype != b.dtype or not (torch.isfinite(a).all() and torch.isfinite(b).all()):
                raise ValueError("invalid or incompatible adapter weights")
            changed |= not torch.equal(a, b)
        if not changed:
            raise ValueError("optimizer produced identical adapter tensors")
    return adapter_version(broadcast)


def qualify(run, step, training_race):
    """Run on the trainer filesystem with the saved broadcast mounted by frozen vLLM."""
    digest = _broadcast(run, step)
    receipt = json.loads((training_race / "result.json").read_text(encoding="utf-8"))
    policy = receipt.get("policy") or {}
    expected_policy = {
        "mode": "training", "checkpoint_step": step, "adapter_version": digest,
        "model": MODEL, "revision": REVISION, "precision": PRECISION,
    }
    if any(policy.get(field) != value for field, value in expected_policy.items()):
        raise ValueError("training race lacks matching verified rollout weights for this checkpoint")
    if receipt.get("action_sample") != "raid-action.json":
        raise ValueError("training race did not record a replay-confirmed action")
    saved = (training_race / "raid-action.json").read_bytes()
    sample_hash = sha256(saved).hexdigest()
    sample = json.loads(saved)
    if not (
        receipt.get("action_sample_sha256") == sample_hash
        and sample["mode"] == "training"
        and sample["trace"] == receipt["traces"][f"{sample['guild']}/{sample['seat']}"]
        and sample.get("replay_id")
        and sample["cast"].get("spell_id")
        and sample["action"].get("action") == "lua"
        and sample["checkpoint_step"] == step
        and sample["race_id"] == receipt["race_id"]
        and sample["model"] == MODEL
        and sample["revision"] == REVISION
        and sample["precision"] == PRECISION
        and sample["adapter_version"] == digest
    ):
        raise ValueError("recorded action and training race have different provenance")
    prefix, action = sample.get("prompt_token_ids"), sample.get("action_token_ids")
    if (not all(isinstance(seq, list) and seq and all(type(t) is int and t >= 0 for t in seq)
                for seq in (prefix, action)) or len(prefix) + len(action) + 1 > CONTEXT_TOKENS):
        raise ValueError("expected complete native action and observation token IDs within the serving window")
    url = inference.inference_url()
    alias = adapter_alias(digest)

    def identity(name, expected):
        target = inference.check_inference(url, served_model=name, exercise_tool=False)
        if target["served_model"] != name or target["adapter_version"] != expected:
            raise ValueError("frozen engine loaded a different adapter")

    identity(MODEL, "base")
    identity(alias, digest)
    # Alternate the order to expose ordinary repeat variation on the same serving fleet.
    base_first = _score(url, MODEL, prefix, action)
    trained = [_score(url, alias, prefix, action), _score(url, alias, prefix, action)]
    base = [base_first, _score(url, MODEL, prefix, action)]
    identity(MODEL, "base")
    identity(alias, digest)
    return {"race_id": receipt["race_id"], "model": MODEL, "revision": REVISION, "precision": PRECISION,
            "step": step, "adapter_version": digest, "action_sha256": sample_hash, **_effect(base, trained)}
