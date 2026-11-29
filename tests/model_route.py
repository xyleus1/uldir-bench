"""Exercise one recursive call against a loopback provider using the released Prime Agent."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from threading import Thread
import tomllib


MODEL = tomllib.loads((Path(__file__).resolve().parents[1] / "configs/uldir/race.toml").read_text("utf-8"))["model"]
CHILD = "Return the child route receipt."
KEY = "loopback-training-seat"


class Provider(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        last = body["messages"][-1]
        if last["role"] == "user" and CHILD in str(last["content"]):
            branch, delta = "child", {"content": "child route recorded"}
        elif not self.server.calls:
            branch = "spawn"
            code = (
                f"import asyncio, rlm\nawait rlm.spawn({CHILD!r}, name='route-check')\n"
                "for _ in range(100):\n"
                "    children = await rlm.list_subagents()\n"
                "    if children and children[0].status == 'completed': break\n"
                "    await asyncio.sleep(0.1)\nprint(children[0].status)"
            )
            delta = {"tool_calls": [{"index": 0, "id": "spawn1", "type": "function",
                                     "function": {"name": "ipython", "arguments": json.dumps({"code": code})}}]}
        else:
            branch, delta = "finish", {"content": "root route recorded"}
        self.server.calls.append((branch, self.path, body["model"], self.headers.get("Authorization")))
        done = "tool_calls" if branch == "spawn" else "stop"
        packets = []
        for content, finish in [({"role": "assistant"}, None), (delta, None), ({}, done)]:
            chunk = {"id": "loopback", "object": "chat.completion.chunk", "model": MODEL, "created": 1,
                     "choices": [{"index": 0, "delta": content, "finish_reason": finish}]}
            packets.append("data: " + json.dumps(chunk) + "\n\n")
        raw = ("".join(packets) + "data: [DONE]\n\n").encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, *args):
        pass


def check(binary, work, server):
    agent_dir = work / "agent"
    agent_dir.mkdir()
    provider = {"api": "openai-completions", "baseUrl": f"http://127.0.0.1:{server.server_port}/v1",
                "apiKey": "PRIME_AGENT_INTERCEPT_KEY", "models": [{"id": MODEL, "reasoning": True, "input": ["text"]}]}
    (agent_dir / "models.json").write_text(json.dumps({"providers": {"uldir": provider}}))
    env = {**os.environ, "PRIME_AGENT_AGENT_DIR": str(agent_dir), "PRIME_AGENT_CODING_AGENT_DIR": str(agent_dir),
           "PRIME_AGENT_INTERCEPT_KEY": KEY, "PRIME_AGENT_TELEMETRY": "0"}
    env.pop("PRIME_AGENT_FAUX_SCRIPT", None)
    try:
        result = subprocess.run([binary, "--provider", "uldir", "--model", MODEL, "--offline",
                                 "--session-dir", str(work / "sessions"),
                                 "-p", "Check the route from a root and one child."], cwd=work, env=env,
                                capture_output=True, text=True, timeout=150)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"Prime Agent timed out after requests {server.calls!r}: {exc.stderr}") from exc
    branches = [call[0] for call in server.calls]
    routes = [call[1:] for call in server.calls]
    if (result.returncode or sorted(set(branches)) != ["child", "finish", "spawn"]
            or any(route != ("/v1/chat/completions", MODEL, f"Bearer {KEY}") for route in routes)):
        raise RuntimeError(f"Prime model routing failed: {branches!r} {routes!r}\n{result.stdout}\n{result.stderr}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="prime-agent")
    args = parser.parse_args()
    binary = shutil.which(args.binary) or str(Path(args.binary).resolve())
    with TemporaryDirectory() as directory, ThreadingHTTPServer(("127.0.0.1", 0), Provider) as server:
        server.calls = []
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            check(binary, Path(directory), server)
        finally:
            server.shutdown()
            thread.join()
    print("Root and recursive child used the intercepted model alias and seat credential.")
