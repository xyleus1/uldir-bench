"""Exercise the released Prime Agent binary with scripted model responses and a loopback RPC fixture."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from threading import Thread


ROOT = Path(__file__).resolve().parents[1]


class ClientFixture(BaseHTTPRequestHandler):
    def do_POST(self):
        call = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.calls.append((self.path, call["method"], call["params"]))
        reply = {"jsonrpc": "2.0", "id": call["id"]}
        if call["method"] == "events.query":
            reply["result"] = [{"seq": 17, "type": "chat"}]
        elif call["method"] == "events.wait":
            reply["result"] = {"events": [], "seq": 17, "timed_out": True}
        elif call["method"] == "script.eval":
            reply["result"] = {"result": 42}
        else:
            reply["error"] = {"code": -32601, "message": "unknown method"}
        raw = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, *args):
        pass


def cell(code):
    return {"content": [{"type": "toolCall", "name": "ipython", "arguments": {"code": code}}]}


def exercise(binary, work, server):
    version = (ROOT / "prime-agent.version").read_text().strip()
    actual = subprocess.check_output([binary, "--version"], text=True).strip()
    if actual != version:
        raise RuntimeError(f"Expected Prime Agent {version}, found {actual}")
    shutil.copyfile(ROOT / "wow.py", work / "wow.py")
    endpoint = f"http://127.0.0.1:{server.server_port}/rpc"
    script = {
        "responses": [
            cell("import sys\nfrom pathlib import Path\nsys.path.insert(0, str(Path.cwd()))\n"
                 f"from wow import Player\np = Player('Runner', {endpoint!r})\n"
                 "cursor = p.events(limit=1)[0]['seq']"),
            cell("reply = p.wait(since=cursor, seconds=1)\n"
                 "assert reply['timed_out'] and reply['seq'] == cursor == 17\n"
                 "assert p.lua('return 6 * 7')['result'] == 42\n"
                 "child = await rlm.spawn('Inspect the pull', name='observer')"),
            "finished",
        ],
        "children": {"observer": {"responses": [
            cell(f"from pathlib import Path\nPath({str(work / 'observer.ok')!r}).write_text('ready')"),
            "observed",
        ]}},
        "repeatLastResponse": True,
    }
    env = dict(os.environ)
    env.update({
        "PRIME_AGENT_CODING_AGENT_DIR": str(work / "agent"),
        "PRIME_AGENT_AGENT_DIR": str(work / "agent"),
        "PRIME_AGENT_FAUX_SCRIPT": json.dumps(script),
    })
    result = subprocess.run(
        [binary, "--offline", "--skill", str(ROOT / "skills/uldir-player/SKILL.md"),
         "--session-dir", str(work / "sessions"), "-p", "Exercise the player connection."],
        cwd=work, env=env, capture_output=True, text=True, timeout=150,
    )
    expected = [
        ("/rpc", "events.query", {"char": "Runner", "since": 0, "types": [], "limit": 1}),
        ("/rpc", "events.wait", {"char": "Runner", "since": 17, "types": [], "timeout_s": 1}),
        ("/rpc", "script.eval", {"char": "Runner", "code": "return 6 * 7"}),
    ]
    if result.returncode or server.calls != expected or not (work / "observer.ok").is_file():
        print(result.stdout, result.stderr)
        for trace in work.rglob("*.jsonl"):
            for line in trace.read_text(encoding="utf-8", errors="replace").splitlines():
                if "toolResult" in line:
                    print(line[:2000])
        raise RuntimeError(f"Prime Agent smoke failed. RPC calls observed: {server.calls!r}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="prime-agent")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory, ThreadingHTTPServer(("127.0.0.1", 0), ClientFixture) as fixture:
        fixture.calls = []
        thread = Thread(target=fixture.serve_forever, daemon=True)
        thread.start()
        try:
            exercise(shutil.which(args.binary) or args.binary, Path(directory), fixture)
        finally:
            fixture.shutdown()
            thread.join()
    print("Passed: persistent player kernel, three LEEROY RPC calls, recursive child session.")
