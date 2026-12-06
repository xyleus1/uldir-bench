import asyncio
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest

from uldir.realm_bridge import BUILD, audit_cutoff, lease_realms, load_realms, opening_roster


class RealmBridgeTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.snapshot = "7" * 64
        self.events = {name: [] for name in opening_roster()}
        self.build = BUILD
        outer = self

        class RPC(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                params, method = req["params"], req["method"]
                name = params["char"]
                response = {"id": req["id"], "jsonrpc": "2.0"}
                if method == "race.identity":
                    response["result"] = {"build": outer.build, "character": name, "map": 1642,
                                          "difficulty": 16, "at_entrance": True, "in_world": True,
                                          "account_security": 0, "guild": self.path.split("/")[1],
                                          "opening_snapshot": outer.snapshot}
                elif method == "events.query":
                    events = outer.events[name]
                    response["result"] = (events[-params["last"]:] if "last" in params else
                                          [e for e in events if e["seq"] > params["since"]][:params["limit"]])
                elif method == "events.watermark":
                    events = outer.events[name]
                    response["result"] = {"through_ms": params["through_ms"], "last_seq": events[-1]["seq"] if events else 0}
                elif method == "script.eval":
                    if params["code"] == "bad lua":
                        response["error"] = {"code": -32010, "message": "invalid player script"}
                    else:
                        response["result"] = {"result": name}
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps(response).encode())

        class Server(ThreadingHTTPServer):
            request_queue_size = 64

        server = Server(("127.0.0.1", 0), RPC)
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        self.logs = []
        guilds = {}
        for i in range(2):
            guild = f"guild-{i}"
            log = self.root / (guild + ".log")
            log.touch()
            self.logs.append(log)
            rpc = f"http://127.0.0.1:{server.server_port}/{guild}/rpc"
            guilds[guild] = {"realm_log": log.name, "players": [
                {"character": name, "rpc_url": rpc} for name in opening_roster()]}
        self.manifest = self.root / "realms.json"
        self.manifest.write_text(json.dumps({"build": BUILD, "opening_snapshot": self.snapshot, "guilds": guilds}))

    def boundary(self, state, millis, *, tick=None):
        return "ULDIR_EVENT " + json.dumps({"v": 1, "map": 1861, "difficulty": 16, "instance": 1,
                                            "boss": "taloc", "tick_ms": millis if tick is None else tick,
                                            "unix_ms": millis, "state": state})

    async def test_collects_only_player_gameplay_between_native_boundaries(self):
        names = opening_roster()
        self.events[names[0]].append({"seq": 1, "t": 500, "type": "death"})
        with lease_realms(self.manifest, 2) as guilds:
            bridge = guilds["guild-0"]
            await bridge.prepare()
            self.assertEqual((await bridge.observe(0))["character"], names[0])
            self.assertEqual(await bridge.act(1, "return me.name()"), {"result": names[1]})
            self.assertIn("script_errors", await bridge.act(1, "bad lua"))
            self.events[names[0]].extend([
                {"seq": 2, "t": 900, "type": "position"},
                {"seq": 3, "t": 1600, "type": "cast_start"},
                {"seq": 4, "t": 1700, "type": "chat", "data": "private note"},
                {"seq": 5, "t": 2200, "type": "position"}])
            self.events[names[1]].append({"seq": 1, "t": 1200, "type": "damage", "data": {"amount": 14}})
            boundaries = [self.boundary("in_progress", 1000), self.boundary("fail", 2000)]
            observed = []
            finished = asyncio.create_task(bridge.wait_pull(observed.append))
            await asyncio.sleep(0)
            with self.logs[0].open("ab", buffering=0) as log:
                log.write((boundaries[0] + "\n" + boundaries[1][:20]).encode())
                for _ in range(50):
                    if observed:
                        break
                    await asyncio.sleep(.01)
                self.assertEqual(observed, boundaries[:1])
                log.write((boundaries[1][20:] + "\n").encode())
            pull = await asyncio.wait_for(finished, 5)
            self.assertEqual(observed, list(pull.realm_lines))
            self.assertEqual([(v["elapsed_ms"], v["type"]) for v in pull.events],
                             [(200, "damage"), (600, "cast_start")])
            self.assertEqual(bridge.cursors[0], 4)
            start, reset = self.boundary("in_progress", 2100), self.boundary("not_started", 2400)
            finished = asyncio.create_task(bridge.wait_pull(observed.append))
            await asyncio.sleep(0)
            with self.logs[0].open("a") as log:
                for entry in [boundaries[1], start, start, reset.replace('"taloc"', '"mother"'), reset]:
                    log.write(entry + "\n")
            second = await asyncio.wait_for(finished, 5)
            self.assertEqual(second.realm_lines, (start, reset))
            self.assertEqual([e["elapsed_ms"] for e in second.events], [100])
        with self.assertRaisesRegex(RuntimeError, "no fresh"):
            with lease_realms(self.manifest, 2):
                pass

    async def test_activity_during_review_is_detected_even_if_guild_never_retries(self):
        with lease_realms(self.manifest, 2) as guilds:
            await asyncio.gather(*(b.prepare() for b in guilds.values()))
            first, rival = guilds.values()
            self.logs[0].write_text(self.boundary("in_progress", 20) + "\n" + self.boundary("done", 30) + "\n")
            first.last_terminal_unix_ms = 30
            result = {"status": "cleared", "winner": "guild-0", "guilds": {
                "guild-0": {"pulls_started": 1, "pulls_completed": 1, "lockouts": {"1": ["taloc"]}, "overtime_ms": 0},
                "guild-1": {"pulls_started": 0, "pulls_completed": 0, "lockouts": {}, "overtime_ms": 0}}}
            self.logs[1].write_text(self.boundary("in_progress", 40) + "\n")
            await audit_cutoff(guilds, result)
            self.logs[1].write_text(self.boundary("in_progress", 25) + "\n")
            with self.assertRaisesRegex(RuntimeError, "native journal and credited"):
                await audit_cutoff(guilds, result)
            with self.assertRaisesRegex(RuntimeError, "before the guild authorized"):
                await rival.wait_pull(lambda _: None)

    async def test_cutoff_audits_overtime_even_when_pull_counts_and_kills_agree(self):
        with lease_realms(self.manifest, 2) as guilds:
            await asyncio.gather(*(b.prepare() for b in guilds.values()))
            guilds["guild-0"].last_terminal_unix_ms = 420_000
            start = self.boundary("in_progress", 1_000) + "\n"
            finish = self.boundary("done", 420_000) + "\n"
            self.logs[0].write_text(start + finish + finish)
            self.logs[1].write_text(start + self.boundary("fail", 421_000) + "\n")
            result = {"status": "cleared", "winner": "guild-0", "guilds": {
                "guild-0": {"pulls_started": 1, "pulls_completed": 1, "lockouts": {"1": ["taloc"]},
                            "overtime_ms": 4_000},
                "guild-1": {"pulls_started": 1, "pulls_completed": 0, "lockouts": {}, "overtime_ms": 0}}}

            await audit_cutoff(guilds, result)

            self.logs[0].write_text(start + self.boundary("done", 419_999, tick=420_000) + "\n")
            with self.assertRaisesRegex(RuntimeError, "native journal and credited"):
                await audit_cutoff(guilds, result)

    async def test_wrong_build_and_old_encounter_rejected_before_play(self):
        self.build = 12340
        with lease_realms(self.manifest, 2) as guilds:
            with self.assertRaisesRegex(ValueError, "unverified BfA"):
                await guilds["guild-1"].prepare()
        self.logs[1].write_text(self.boundary("in_progress", 50) + "\n")
        with lease_realms(self.manifest, 2) as guilds:
            with self.assertRaisesRegex(ValueError, "already contains"):
                await guilds["guild-1"].prepare()

    def test_refuses_shared_journals_and_shared_rpc_seats(self):
        cfg = json.loads(self.manifest.read_text())
        cfg["guilds"]["guild-1"]["realm_log"] = self.logs[0].name
        self.manifest.write_text(json.dumps(cfg))
        with self.assertRaisesRegex(ValueError, "distinct realm"):
            load_realms(self.manifest, 2)
        cfg["guilds"]["guild-1"]["realm_log"] = self.logs[1].name
        cfg["guilds"]["guild-1"]["players"] = cfg["guilds"]["guild-0"]["players"]
        self.manifest.write_text(json.dumps(cfg))
        with self.assertRaisesRegex(ValueError, "seat reused"):
            load_realms(self.manifest, 2)

    def test_unused_reservations_are_released(self):
        cfg = json.loads(self.manifest.read_text())
        for guild in cfg["guilds"].values():
            guild["rpc_url"] = guild.pop("players")[0]["rpc_url"]
        self.manifest.write_text(json.dumps(cfg))
        with lease_realms(self.root, 2):
            with self.assertRaisesRegex(RuntimeError, "no fresh"):
                with lease_realms(self.root, 2):
                    pass
        with lease_realms(self.root, 2) as guilds:
            self.assertEqual(len(guilds["guild-1"].characters), 20)
        cfg["opening_snapshot"] = "9" * 64
        (self.root / "different.json").write_text(json.dumps(cfg))
        with self.assertRaisesRegex(ValueError, "same opening snapshot"):
            with lease_realms(self.root, 2):
                pass
