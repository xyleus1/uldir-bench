"""Read the model and active LoRA directly from a vLLM API worker.

Run this module on a PEFT directory to print its frozen serving name.
"""
import asyncio
from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
import re
from secrets import compare_digest


def _files(path):
    # The pinned Prime filesystem broadcaster writes one PEFT safetensors file.
    return (path / "adapter_config.json", path / "adapter_model.safetensors")


def _signature(files):
    return tuple((s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns) for s in
                 (f.stat() for f in files))


@lru_cache(maxsize=32)
def _digest(files, signature):
    digest = sha256()
    for file, (_, size, _, _) in zip(files, signature, strict=True):
        digest.update(file.name.encode() + b"\0" + str(size).encode() + b"\0")
        with file.open("rb") as stream:
            while chunk := stream.read(4 << 20):
                digest.update(chunk)
    if _signature(files) != signature:
        raise ValueError("adapter changed while its contents were being verified")
    return digest.hexdigest()


def adapter_digest(path):
    files = _files(Path(path))
    return _digest(files, _signature(files))


def adapter_version(path):
    return "sha256:" + adapter_digest(path)


def loaded_policy(state, served):
    vllm = state.vllm_config
    config = vllm.model_config
    parallel, scheduler = vllm.parallel_config, vllm.scheduler_config
    registry = state.openai_serving_models
    adapter = registry.lora_requests.get(served)
    if adapter is None and not registry.is_base_model(served):
        raise ValueError("unknown served model")
    identity = {
        "model": config.model, "served_model": served, "revision": config.revision,
        "precision": str(config.dtype).removeprefix("torch."),
        "tokenizer": config.tokenizer, "tokenizer_revision": config.tokenizer_revision,
        "context_tokens": config.max_model_len, "quantization": config.quantization,
        "load_format": vllm.load_config.load_format,
        "capacity": {
            "tensor_parallel_size": parallel.tensor_parallel_size,
            "pipeline_parallel_size": parallel.pipeline_parallel_size,
            "data_parallel_size": parallel.data_parallel_size,
            "max_num_seqs": scheduler.max_num_seqs,
            "max_num_batched_tokens": scheduler.max_num_batched_tokens,
            "cache_dtype": vllm.cache_config.cache_dtype,
        },
        "adapter_version": "base", "checkpoint_step": None, "adapter_root": None,
    }
    if adapter is not None:
        path = Path(adapter.path)
        identity["adapter_root"] = str(path)
        identity["adapter_version"] = adapter_version(path)
        for part in reversed(path.parts):
            if match := re.fullmatch(r"step_(\d+)", part):
                identity["checkpoint_step"] = int(match[1])
                break
        if registry.lora_requests.get(served) is not adapter:
            raise ValueError("adapter switched during identity check")
    return identity


async def policy_identity(request, call_next):
    if request.method != "GET" or request.url.path != "/uldir/policy":
        return await call_next(request)
    from starlette.responses import JSONResponse

    if key := os.environ.get("VLLM_API_KEY"):
        if not compare_digest(request.headers.get("authorization", "").encode(), ("Bearer " + key).encode()):
            return JSONResponse({"error": "invalid credentials"}, status_code=401)
    try:
        identity = await asyncio.to_thread(loaded_policy, request.app.state,
                                           request.query_params.get("model", ""))
    except (ValueError, OSError):
        return JSONResponse({"error": "unable to verify loaded policy"}, status_code=409)
    return JSONResponse(identity)


if __name__ == "__main__":
    import sys
    print("uldir-" + adapter_digest(sys.argv[1]))
