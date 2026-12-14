"""Run the live scorer and msgboard against a local, scripted player transport."""
import asyncio
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch

from uldir.smoke import drive, smoke
from wow import RPCError


class LiveSmokeContract(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.log = self.root / "realm.log"
        self.log.touch()
        self.map = 1642
        self.session = "login-1"
        self.graphical = False
        self.floor = 1120.95
        self.frames = 0
        self.approach = []
        self.interactions = 0
        self.started = False
        self.terminal = False
        self.identity_guid = "Player-1-42"
        self.spell_source = self.identity_guid
        self.stamp = 2000
        self.last_seq = 1
        self.instance_after = 7
        self.fixture = {"build": 35662, "opening_snapshot": "9"*64, "purpose": "smoke",
                        "guild": "smoke", "realm_log": str(self.log), "spell_id": 100780}
        outer = self

        class RPC(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                self.send_response(200)
                self.end_headers()
                result = outer.handle(req["method"], req["params"])
                self.wfile.write(json.dumps({"jsonrpc": "2.0", "id": req["id"], "result": result}).encode())

        server = ThreadingHTTPServer(("127.0.0.1", 0), RPC)
        worker = Thread(target=server.serve_forever, kwargs={"poll_interval": .01}, daemon=True)
        worker.start()
        self.addCleanup(server.server_close)
        self.addCleanup(worker.join)
        self.addCleanup(server.shutdown)
        self.fixture["player"] = {"character": "Justwaitm", "rpc_url": f"http://127.0.0.1:{server.server_port}/rpc"}
        self.manifest = self.root / "smoke.json"
        self.manifest.write_text(json.dumps(self.fixture))
        context = patch.dict("os.environ", ULDIR_RUNS=str(self.root / "runs"))
        context.start()
        self.addCleanup(context.stop)

    def emit(self, marker, **fields):
        with self.log.open("a") as f:
            f.write(marker + " " + json.dumps(dict(map=1861, difficulty=16, **fields)) + "\n")

    def handle(self, method, params):
        if method == "race.identity":
            return dict(build=35662, opening_snapshot=self.fixture["opening_snapshot"], character="Justwaitm",
                        session_id=self.session, guid=self.identity_guid, guild="smoke", in_world=True,
                        at_entrance=self.map == 1642, map=self.map, difficulty=16, account_security=0,
                        sdk="uldir-bfa-v1" if self.graphical else None)
        if method == "race.reconnect":
            self.session = "login-2"
            self.emit("ULDIR_PLAYER", character="Justwaitm", instance=self.instance_after)
            return {}
        if method == "script.eval":
            code = params["code"]
            if "me.state" in code:
                self.frames += 1
                return {"result": {"map": self.map, "difficulty": 16, "alive": True,
                                   "sample_ms": self.frames * 300, "position": {"z": self.floor}}}
            if "move.forward" in code:
                if self.map == 1642:
                    self.map = 1861
                    self.emit("ULDIR_PLAYER", character="Justwaitm", instance=7)
                else:
                    self.approach.append(self.frames)
                return {"result": {"map": self.map, "observed_displacement": True, "position": {"z": self.floor}}}
            if "target.name" in code:
                return {"result": {"name": "Taloc"}}
            if "spells.info" in code:
                return {"result": {"known": True, "target_in_range": bool(self.interactions)}}
            if "move.approach" in code:
                self.interactions += 1
                return {"result": {"sent": True, "observed_movement": True}}
            if "spells.cast" in code and not self.started:
                self.started = True
                self.emit("ULDIR_EVENT", v=1, tick_ms=1000, unix_ms=1000, instance=7, boss="taloc", state="in_progress")
            if code == "return spells.cast(100780)" and not self.terminal:
                self.emit("ULDIR_EVENT", v=1, tick_ms=2000, unix_ms=2000, instance=7, boss="taloc", state="fail")
                self.terminal = True
            return {"result": {}}
        if method == "events.watermark":
            # The buffered cast becomes available after the realm has completed the pull.
            self.cast = {"seq": 1, "t": 1500, "type": "spell_cast",
                         "data": {"spell_id": 100780, "source_guid": self.spell_source}}
            return {"through_ms": self.stamp, "last_seq": self.last_seq}
        if method == "events.query":
            return [self.cast] if hasattr(self, "cast") else []
        raise AssertionError(method)

    def test_delayed_cast_read_from_other_guild_and_reconnect(self):
        receipt = smoke(self.manifest, timeout=10)
        self.assertEqual((receipt["outcome"], receipt["instance"], receipt["events"]), ("fail", 7, 1))
        self.assertTrue(receipt["reconnected"])
        with self.assertRaisesRegex(ValueError, "already reserved"):
            smoke(self.manifest, timeout=10)

    def test_other_players_cast_does_not_pass(self):
        self.spell_source = "Player-1-99"
        with self.assertRaisesRegex(RuntimeError, "confirmed requested cast"):
            smoke(self.manifest, timeout=10)

    def test_unconfirmed_replay_interval_does_not_pass(self):
        self.stamp = 1999
        with self.assertRaisesRegex(RuntimeError, "watermark"):
            smoke(self.manifest, timeout=10)

    def test_empty_player_footage_does_not_pass(self):
        self.last_seq = 0
        with self.assertRaisesRegex(RuntimeError, "no player-visible"):
            smoke(self.manifest, timeout=10)

    def test_same_map_in_a_new_instance_does_not_pass(self):
        self.instance_after = 9
        with self.assertRaisesRegex(RuntimeError, "same ordinary character"):
            smoke(self.manifest, timeout=10)

    def run_graphical_smoke(self):
        self.graphical = True
        self.fixture["entry_position"] = [-349.704, -255.621, 1120.95]
        self.fixture["route"] = [{"action": "forward", "seconds": 0.25}]
        self.manifest.write_text(json.dumps(self.fixture))
        return smoke(self.manifest, timeout=10)

    def test_graphical_approach_waits_for_fresh_frames_after_the_portal(self):
        result = self.run_graphical_smoke()
        self.assertEqual(self.approach, [2])
        self.assertEqual(self.interactions, 1)
        commands = (Path(result["directory"]) / "approach.jsonl").read_text()
        self.assertNotIn("spells.cast(117952)", commands)
        self.assertIn("move.approach()", commands)
        self.assertIn("spells.cast(100780)", commands)

    def test_graphical_approach_rejects_a_fall_before_the_pull(self):
        self.floor -= 20
        with self.assertRaisesRegex(RuntimeError, "fell below the Taloc approach floor"):
            self.run_graphical_smoke()
        self.assertFalse(self.started)


class ApproachLockTests(unittest.IsolatedAsyncioTestCase):
    async def run_conflict(self, record_terminal):
        entered = asyncio.get_running_loop().create_future()
        entered.set_result(7)
        started, ended = asyncio.Event(), asyncio.Event()
        started.set()
        actions, trace = [], []

        class Bridge:
            async def act(self, seat, code):
                actions.append(code)
                if record_terminal:
                    ended.set()
                raise RPCError("busy", code=-32050, detail="another operation has control of this seat")

        await drive(Bridge(), None, {}, {}, entered, started, ended, trace)
        return actions, trace

    async def test_lock_at_native_terminal_stops_all_additional_input(self):
        actions, trace = await self.run_conflict(True)
        self.assertEqual(actions, ['return target.name("Taloc")'])
        self.assertEqual(trace[0]["script_errors"], ["another operation has control of this seat"])

    async def test_lock_before_native_terminal_still_fails(self):
        with self.assertRaises(RPCError):
            await self.run_conflict(False)
