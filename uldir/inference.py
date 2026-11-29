"""Start the pinned frozen policy on the allocated host and exercise its actual serving API."""
from hashlib import sha256
import csv
import json
import os
from pathlib import Path
import subprocess
from urllib.request import Request, urlopen

MODEL = "Qwen/Qwen3-8B"
BASE = "http://127.0.0.1:8000/v1"


def ensure_inference(private_root):
    root = Path(private_root).resolve()
    device = os.environ.get("ULDIR_INFER_GPU", "0")
    info = subprocess.run(["nvidia-smi", "--id=" + device, "--query-gpu=name,memory.total,driver_version",
                           "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True, timeout=15)
    devices = list(csv.reader(info.stdout.splitlines(), skipinitialspace=True))
    if len(devices) != 1 or len(devices[0]) != 3:
        raise RuntimeError("ULDIR_INFER_GPU must select one visible NVIDIA GPU for the frozen policy")
    name, memory, driver = devices[0]
    cache = root / "model-cache"
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    compose = Path(__file__).resolve().parents[1] / "world/inference.compose.yml"
    project = "uldir-infer-" + sha256(os.fsencode(root)).hexdigest()[:12]
    cmd = ["docker", "compose", "-p", project, "-f", str(compose)]
    env = {**os.environ, "ULDIR_MODEL_CACHE": str(cache)}
    subprocess.run([*cmd, "up", "-d", "--wait", "--wait-timeout", "3600"], check=True, env=env)
    # /health is also green on a service with the wrong model. Exercise the interface
    # used by Prime Agent and verify that a forced tool response is actually decoded.
    with urlopen(BASE + "/models", timeout=10) as response:
        models = json.load(response)["data"]
    if not any(m.get("id") == MODEL and m.get("max_model_len", 0) >= 16384 for m in models):
        raise RuntimeError("local inference failed the Qwen3-8B model/window check")
    tool = {"type": "function", "function": {"name": "ready", "description": "signal readiness",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}}
    payload = {"model": MODEL, "messages": [{"role": "user", "content": "Call the ready tool."}],
               "tools": [tool], "tool_choice": {"type": "function", "function": {"name": "ready"}},
               "max_tokens": 128, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
    req = Request(BASE + "/chat/completions", data=json.dumps(payload).encode(),
                  headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=120) as response:
        calls = json.load(response)["choices"][0]["message"].get("tool_calls") or []
    if len(calls) != 1 or calls[0]["function"]["name"] != "ready" or json.loads(calls[0]["function"]["arguments"]) != {}:
        raise RuntimeError("local inference failed the ordinary tool-call test")
    return {"base_url": BASE, "model": MODEL, "project": project, "context_tokens": 16384,
            "device": device, "gpu": name, "vram_mib": int(memory), "driver": driver}
