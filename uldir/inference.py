"""Stage the frozen policy across existing GPU hosts, or verify an existing service."""
from concurrent.futures import ThreadPoolExecutor, wait
import csv
from hashlib import sha256
import ipaddress
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

from .policy import (
    ADAPTER_ALIAS, ADAPTER_VERSION, CONTEXT_TOKENS, MODEL, PRECISION, REVISION, WEIGHT_BYTES, adapter_alias,
)

BASE = "http://127.0.0.1:8000/v1"
COMPOSE = Path(__file__).resolve().parents[1] / "world/inference.compose.yml"
UPSTREAM_IMAGE = "vllm/vllm-openai:v0.34.0@sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1"


def _inventory():
    document = json.loads(Path(os.environ["ULDIR_INFERENCE_CLUSTER"]).read_text(encoding="utf-8-sig"))
    nodes = document["nodes"]
    if not nodes or len(nodes) > 92:
        raise ValueError("inference inventory requires 1 to 92 GPU hosts")
    for node in nodes:
        address = ipaddress.IPv4Address(node["address"])
        if not address.is_private or address.is_unspecified or address.is_reserved:
            raise ValueError("rank addresses must be private IPv4 interface addresses")
        if len(nodes) > 1 and address.is_loopback:
            raise ValueError("distributed ranks need routable private addresses")
        if not node["context"] or not PurePosixPath(node["cache"]).is_absolute():
            raise ValueError("each node needs a Docker context and absolute Linux cache path")
    for key in ("context", "address"):
        if len({node[key] for node in nodes}) != len(nodes):
            raise ValueError(f"duplicate rank {key}")
    if document.get("adapter_path") and not PurePosixPath(document["adapter_path"]).is_absolute():
        raise ValueError("adapter_path must be an absolute path accessible on all nodes")
    return document


def inference_url():
    if override := os.environ.get("ULDIR_INFERENCE_URL"):
        return override.rstrip("/")
    if os.environ.get("ULDIR_INFERENCE_CLUSTER"):
        return f"http://{_inventory()['nodes'][0]['address']}:8000/v1"
    return BASE


def request_json(url, payload=None, timeout=15):
    headers = {"Content-Type": "application/json"}
    if token := os.environ.get("ULDIR_INFERENCE_API_KEY"):
        headers["Authorization"] = "Bearer " + token
    data = None if payload is None else json.dumps(payload).encode()
    with urlopen(Request(url, data=data, headers=headers), timeout=timeout) as response:
        return json.load(response)


def _check_tool_call(base, served):
    ready_tool = {
        "name": "ready",
        "description": "Signal readiness.",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
    }
    payload = {
        "model": served,
        "messages": [{"role": "user", "content": "Call the ready tool."}],
        "tools": [{"type": "function", "function": ready_tool}],
        "tool_choice": "auto",
        "max_tokens": 512,
        "temperature": 0,
        "chat_template_kwargs": {"reasoning_effort": "low"},
    }
    response = request_json(base + "/chat/completions", payload, timeout=180)
    try:
        choice, = response["choices"]
        call, = choice["message"]["tool_calls"]
        ready = (
            response["model"] == served
            and choice["finish_reason"] == "tool_calls"
            and call["type"] == "function"
            and call["function"]["name"] == "ready"
            and json.loads(call["function"]["arguments"]) == {}
        )
    except (KeyError, TypeError, ValueError):
        ready = False
    if not ready:
        raise RuntimeError("endpoint failed the tool-call test on the selected policy")


def check_inference(base_url=None, *, served_model=None, exercise_tool=True, training=False):
    """Inspect the running engine and verify the same OpenAI route used in rollouts."""
    base = (base_url or inference_url()).rstrip("/")
    if urlsplit(base).scheme not in ("http", "https") or not base.endswith("/v1"):
        raise ValueError("inference URL must be an OpenAI API base ending in /v1")
    served = served_model or os.environ.get("ULDIR_SERVED_MODEL") or MODEL
    identity = request_json(base[:-3] + "/uldir/policy?" + urlencode({"model": served}))
    cards = {m["id"]: m for m in request_json(base + "/models")["data"]}
    expected = {"model": MODEL, "revision": REVISION, "precision": PRECISION, "tokenizer": MODEL,
                "tokenizer_revision": REVISION, "served_model": served, "quantization": None}
    for key, value in expected.items():
        if key not in identity or identity[key] != value:
            raise RuntimeError(f"loaded policy {key} mismatch for {served}")
    if identity.get("load_format") not in ("auto", "hf", "safetensors", "fastsafetensors", "pt"):
        raise RuntimeError("unverified vLLM weight loader")
    capacity = identity.get("capacity", {})
    if (any(type(capacity.get(k)) is not int or capacity[k] < 1 for k in
            ("tensor_parallel_size", "pipeline_parallel_size", "data_parallel_size",
             "max_num_seqs", "max_num_batched_tokens")) or not capacity.get("cache_dtype")):
        raise RuntimeError("missing live vLLM serving capacity")
    base_id = MODEL + "-base" if training else MODEL
    base_card = cards.get(base_id, {})
    if (base_card.get("root") != MODEL or identity.get("context_tokens", 0) < CONTEXT_TOKENS
            or base_card.get("max_model_len") != identity["context_tokens"]):
        raise RuntimeError("loaded model card or context window mismatch")
    adapter = identity.get("adapter_version")
    if training or served != MODEL:
        if not isinstance(adapter, str) or not ADAPTER_VERSION.fullmatch(adapter):
            raise RuntimeError("unable to identify loaded adapter")
        if training:
            if (served != MODEL or type(identity.get("checkpoint_step")) is not int
                    or identity["checkpoint_step"] < 0):
                raise RuntimeError("training requires a registered Prime adapter with a checkpoint step")
        elif served != adapter_alias(adapter):
            raise RuntimeError("frozen adapter alias disagrees with checkpoint contents")
        card = cards.get(served, {})
        if (not identity.get("adapter_root") or card.get("root") != identity["adapter_root"]
                or card.get("parent") != base_id):
            raise RuntimeError("adapter registration disagrees with model card")
    elif adapter != "base" or identity.get("adapter_root") is not None:
        raise RuntimeError("base model has an unexpected adapter")
    if exercise_tool:
        _check_tool_call(base, served)
    return {"base_url": base, **{k: identity[k] for k in
            ("model", "served_model", "revision", "precision", "tokenizer_revision", "context_tokens",
             "adapter_version", "checkpoint_step", "capacity")}}


def _docker(node, args, **kwargs):
    return subprocess.run(["docker", "--context", node["context"], *args], check=True,
                          text=True, **kwargs)


def _gpus(node):
    result = _docker(node, ["run", "--rm", "--network", "none", "--gpus", "all", "--entrypoint",
                            "nvidia-smi", UPSTREAM_IMAGE, "--query-gpu=uuid,memory.total,compute_cap",
                            "--format=csv,noheader,nounits"], capture_output=True)
    return [(uuid, int(memory), float(sm)) for uuid, memory, sm in
            csv.reader(result.stdout.splitlines(), skipinitialspace=True)]


def _tensor_size(devices):
    tensor = len(devices[0])
    if tensor not in (1, 2, 4, 8, 16, 32) or any(len(node) != tensor for node in devices):
        raise RuntimeError("ranks need equal GPU counts dividing the 64 attention heads")
    flat = [gpu for node in devices for gpu in node]
    if len({uuid for uuid, _, _ in flat}) != len(flat) or min(sm for _, _, sm in flat) < 8:
        raise RuntimeError("each rank requires distinct BF16-capable GPUs")
    capacity = min(memory for _, memory, _ in flat) * 2**20 * len(flat)
    if capacity * 0.9 < WEIGHT_BYTES:
        raise RuntimeError("aggregate GPU memory cannot hold the pinned BF16 weights")
    return tensor


def _rank_config(inventory, rank, tensor, served):
    nodes = inventory["nodes"]
    head = nodes[0]["address"]
    command = [MODEL, "--revision", REVISION, "--tokenizer-revision", REVISION, "--dtype", PRECISION,
               "--max-model-len", str(CONTEXT_TOKENS), "--tensor-parallel-size", str(tensor),
               "--pipeline-parallel-size", str(len(nodes)), "--nnodes", str(len(nodes)),
               "--node-rank", str(rank), "--master-addr", head, "--distributed-executor-backend", "mp",
               "--gpu-memory-utilization", "0.90", "--enable-auto-tool-choice",
               "--tool-call-parser", "qwen3_coder", "--reasoning-parser", "qwen3"]
    env = {"VLLM_HOST_IP": nodes[rank]["address"]}
    if interface := inventory.get("interface"):
        env.update(NCCL_SOCKET_IFNAME=interface, GLOO_SOCKET_IFNAME=interface)
    service = {"command": command, "environment": env}
    if served != MODEL:
        if not ADAPTER_ALIAS.fullmatch(served) or not inventory.get("adapter_path"):
            raise ValueError("a frozen adapter needs a content-addressed alias and adapter_path")
        service["volumes"] = [{"type": "bind", "source": inventory["adapter_path"],
                               "target": "/uldir-adapter", "read_only": True,
                               "bind": {"create_host_path": False}}]
        command += ["--enable-lora", "--max-lora-rank", "32", "--lora-target-modules", "o_proj",
                    "--lora-modules", served + "=/uldir-adapter"]
    elif inventory.get("adapter_path"):
        raise ValueError("set ULDIR_SERVED_MODEL to select the mounted checkpoint")
    command += ["--headless"] if rank else ["--host", head, "--port", "8000",
                                             "--middleware", "uldir.vllm_identity.policy_identity"]
    return {"services": {"qwen": service}}


def _compose(node, project, config, args, **kwargs):
    return _docker(node, ["compose", "-p", project, "-f", str(COMPOSE), "-f", "-", *args],
                   input=json.dumps(config), env={**os.environ, "ULDIR_MODEL_CACHE": node["cache"]}, **kwargs)


def _wait_for_health(base, nodes, project, configs):
    deadline = time.monotonic() + 10800
    while True:
        try:
            # /health is empty on success.
            with urlopen(base[:-3] + "/health", timeout=10):
                break
        except (HTTPError, URLError, TimeoutError) as exc:
            for node, config in zip(nodes, configs, strict=True):
                result = _compose(node, project, config, ["ps", "--all", "--format", "json", "qwen"],
                                  capture_output=True)
                if '"exited"' in result.stdout.lower() or '"dead"' in result.stdout.lower():
                    raise RuntimeError(f"vLLM exited on {node['context']}; inspect {project} logs") from exc
            if time.monotonic() >= deadline:
                raise RuntimeError(f"vLLM startup exceeded three hours; inspect {project} logs") from exc
            time.sleep(10)


def ensure_inference(private_root):
    """Start all pipeline ranks together. Only explicitly inventoried hosts are modified."""
    base = inference_url()
    if not os.environ.get("ULDIR_INFERENCE_CLUSTER"):
        return check_inference(base)
    inventory = _inventory()
    nodes = inventory["nodes"]
    served = os.environ.get("ULDIR_SERVED_MODEL") or MODEL
    project = "uldir-infer-" + sha256(os.fsencode(Path(private_root).resolve())).hexdigest()[:12]
    with ThreadPoolExecutor(max_workers=len(nodes)) as pool:
        tensor = _tensor_size(list(pool.map(_gpus, nodes)))
        configs = [_rank_config(inventory, rank, tensor, served) for rank in range(len(nodes))]

        def container_ids(rank):
            result = _compose(nodes[rank], project, configs[rank], ["ps", "--all", "--quiet", "qwen"],
                              capture_output=True)
            return result.stdout.split()

        existing_containers = list(pool.map(container_ids, range(len(nodes))))

        def start_rank(rank):
            _compose(nodes[rank], project, configs[rank], ["up", "-d", "--build", "qwen"])

        futures = []
        try:
            for rank in range(len(nodes)):
                futures.append(pool.submit(start_rank, rank))
            for future in futures:
                future.result()
            _wait_for_health(base, nodes, project, configs)
            receipt = check_inference(base, served_model=served)
            capacity = receipt["capacity"]
            parallelism = (
                capacity["tensor_parallel_size"], capacity["pipeline_parallel_size"], capacity["data_parallel_size"],
            )
            if parallelism != (tensor, len(nodes), 1):
                raise RuntimeError("live endpoint parallelism disagrees with staged GPU topology")
        except BaseException as error:
            # Other ranks can still be starting after the first rank fails.
            for future in futures:
                future.cancel()
            wait(futures)
            for rank, existing in enumerate(existing_containers):
                if not existing:
                    try:
                        if created := container_ids(rank):
                            _docker(nodes[rank], ["stop", *created], capture_output=True)
                    except (OSError, subprocess.CalledProcessError) as cleanup:
                        error.add_note(f"Check remaining rank {rank} of {project}: {cleanup}")
            raise
    return {**receipt, "project": project, "ranks": len(nodes), "tensor_parallel": tensor}
