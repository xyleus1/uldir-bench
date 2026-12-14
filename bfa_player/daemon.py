"""Private JSON-RPC endpoint for one ordinary build-35662 client and display."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import math
import os
from pathlib import Path
import subprocess
import threading
import time

from .display import Display
from .observations import Observations, Unavailable
from .sdk import PlayerSDK


class Seat:
    def __init__(self, config, sdk, reconnect):
        self.config, self.sdk, self.reconnect = config, sdk, reconnect

    def identity(self):
        state = self.sdk.obs.current()
        config = self.config
        if (
            state.get("name") != config["character"]
            or state.get("build") != 35662
            or not state.get("guid")
        ):
            raise Unavailable("wrong live character or game build")
        pos = state.get("position") or {}
        point = config["entrance"]
        at_entrance = (
            state["map"] == 1642
            and pos.get("x") is not None
            and pos.get("y") is not None
            and math.hypot(pos["x"] - point["x"], pos["y"] - point["y"]) <= point["radius"]
        )
        return {
            "character": state["name"],
            "guild": config["guild"],
            "guid": state["guid"],
            "sdk": "uldir-bfa-v1",
            "build": state["build"],
            "client_sha256": os.getenv("ULDIR_CLIENT_SHA256"),
            "map": state["map"],
            "difficulty": state["difficulty"],
            "at_entrance": at_entrance,
            "in_world": True,
            "session_id": self.sdk.obs.session,
            "opening_snapshot": config["opening_snapshot"],
            "account_security": config["account_security"],
        }

    def dispatch(self, method, params):
        if not isinstance(params, dict) or params.get("char") != self.config["character"]:
            raise ValueError("endpoint belongs to a different character")
        if method == "race.identity":
            return self.identity()
        if method == "race.reconnect":
            previous = self.identity()["session_id"]
            with self.sdk.inputs:
                self.reconnect(previous)
            identity = self.identity()
            if identity["session_id"] == previous:
                raise Unavailable("client has not re-entered a new session")
            return identity
        if method == "events.query":
            return self.sdk.obs.query(
                params.get("since", 0),
                params.get("limit", 50),
                params.get("last"),
                params.get("types", ()),
            )
        if method == "events.watermark":
            return self.sdk.watermark(params["through_ms"])
        if method == "events.wait":
            since = params.get("since", self.sdk.obs.seq)
            timeout = params.get("timeout_s", 5)
            if type(timeout) not in (float, int) or not 0 < timeout <= 600:
                raise ValueError("invalid wait")
            try:
                return self.sdk.obs.wait(
                    lambda: self.sdk.obs.query(since, 50, None, params.get("types", ())), timeout
                )
            except TimeoutError:
                return []
        if method == "script.eval":
            self.identity()
            return self.sdk.evaluate(params["code"])
        raise NotImplementedError("unknown RPC method")


def server(address, seat):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass  # High-frequency actions and login details stay out of host access logs.

        def do_POST(self):
            if self.path != "/rpc":
                self.send_error(404)
                return
            ident, method = None, None
            try:
                n = int(self.headers.get("Content-Length", "0"))
                if not 0 < n < 64 * 1024:
                    raise ValueError("invalid request length")
                request = json.loads(self.rfile.read(n))
                if not isinstance(request, dict) or request.get("jsonrpc") != "2.0":
                    raise ValueError("expected JSON-RPC 2.0")
                ident = request["id"]
                if not isinstance(ident, (int, str)) or isinstance(ident, bool):
                    raise ValueError("invalid request ID")
                method = request["method"]
                result = seat.dispatch(method, request["params"])
                body = {"result": result}
            except NotImplementedError as exc:
                body = {"error": {"code": -32601, "message": str(exc)}}
            except (TypeError, KeyError, ValueError, TimeoutError) as exc:
                code = -32010 if method == "script.eval" else -32602
                body = {"error": {"code": code, "message": str(exc)[:512]}}
            except Exception as exc:
                logging.error("player endpoint unavailable: %s", type(exc).__name__)
                body = {"error": {"code": -32050, "message": str(exc)[:512]}}
            payload = json.dumps({"id": ident, "jsonrpc": "2.0", **body}, allow_nan=False).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    return ThreadingHTTPServer(address, Handler)


def monitor(display, observations, stopped):
    next_ready = next_replay = replay_deadline = 0.0
    pending = None
    try:
        for frame in display.frames():
            if stopped.is_set():
                return
            with observations.changed:
                status = (observations.session, observations.ordinal + 1)
                reconnecting = observations.reconnecting
            now = time.monotonic()
            if reconnecting and frame[0] == status[0]:
                continue
            if pending and frame[0] != pending[0]:
                pending = None
            if pending and now >= replay_deadline:
                raise Unavailable("missing player display frame; replay cannot be verified")
            if frame[0] == status[0] and type(frame[1]) is int and frame[1] > status[1]:
                if pending != status:
                    pending = status
                    next_replay, replay_deadline = 0.0, now + 18
                if now >= next_replay:
                    display.command(f"/ubq 0 replay {status[1]}")
                    next_replay = time.monotonic() + 2
                continue
            observations.accept(frame)
            if pending and observations.ordinal >= pending[1]:
                pending = None
            if frame[1] == 1 and now >= next_ready:
                display.command("/ubq 0 ready")
                next_ready = time.monotonic() + 1
    except Exception as exc:
        observations.fail(exc)
        logging.error("stopped reading client display: %s", exc)


class Client:
    def __init__(self, exe, observations):
        self.exe, self.obs = exe, observations
        self.process = None
        self.lock = threading.Lock()

    def login(self, previous=None):
        with self.lock:
            cold_start = self.process is None
            login_timeout = int(os.environ.get("ULDIR_STARTUP_LOGIN_TIMEOUT", "600")) if cold_start else 180
            previous = previous or self.obs.session
            if self.process is not None and self.process.poll() is None:
                # The seat owns its private Wine prefix. Close its client and wait until it exits.
                subprocess.run(["wineserver", "-k"], check=True, timeout=15)
                self.process.wait(timeout=20)
            with self.obs.changed:
                self.obs.reconnecting = True
                self.obs.state = {}
                self.obs.tick = 0.0
            self.process = subprocess.Popen(
                ["wine", str(self.exe), "-windowed", "-d3d11"], cwd=self.exe.parent
            )
            login_env = {**os.environ, "ULDIR_LOGIN_SECONDS": str(login_timeout)}
            subprocess.run(["/opt/uldir/login"], check=True, timeout=login_timeout + 5, env=login_env)
            self.obs.wait(lambda: self.obs.session != previous and self.obs.state.get("calibrated"),
                          180 if cold_start else 45)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("/seat/seat.json"))
    parser.add_argument("--exe", required=True, type=Path)
    parser.add_argument("--port", type=int, default=int(os.getenv("RPC_PORT", "8780")))
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if (
        config.get("account_security") != 0
        or type(config.get("account_security")) is not int
        or len(config.get("opening_snapshot", "")) != 64
        or not 0 < config["entrance"]["radius"] <= 200
    ):
        raise ValueError("expected an ordinary player from an attested entrance snapshot")
    display = Display(os.environ["DISPLAY"])
    obs = Observations(args.config.parent / "player-events.sqlite")
    sdk = PlayerSDK(display, obs)
    client = Client(args.exe, obs)
    stopped = threading.Event()
    thread = threading.Thread(target=monitor, args=(display, obs, stopped), daemon=True)
    thread.start()
    try:
        client.login()
        endpoint = server(("0.0.0.0", args.port), Seat(config, sdk, client.login))
        with endpoint:
            endpoint.serve_forever()
    finally:
        stopped.set()


if __name__ == "__main__":
    main()
