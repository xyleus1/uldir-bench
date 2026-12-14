import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch
from urllib.request import Request, urlopen

from bfa_player.daemon import Seat, monitor, server
from bfa_player.display import Display, read_frame
from bfa_player.launch import prepare
from bfa_player.observations import Observations, Unavailable
from bfa_player.sdk import PlayerSDK
from wow import Player, RPCError


ROOT = Path(__file__).resolve().parents[1]
HAS_LUA = bool(importlib.util.find_spec("lupa"))
HAS_PIL = bool(importlib.util.find_spec("PIL"))
STATE = dict(
    name="Justwaitm",
    guid="Player-1-00000001",
    build=35662,
    map=1642,
    difficulty=16,
    position={"x": 12, "y": 13},
    viewport=[1024, 768],
    calibrated=True,
    alive=True,
    health=123,
)


class Screen:
    """A responding window for transport tests. Live acceptance uses the real game window."""

    def __init__(self, obs):
        self.obs = obs

    def command(self, text):
        _, nonce, op, *args = text.split()
        self.last_op = op
        stamp = time.time_ns() // 1_000_000
        self.obs.accept(
            [
                self.obs.session,
                self.obs.ordinal + 1,
                [
                    [
                        stamp,
                        "_reply",
                        {"id": nonce, "value": {"calibrated": True} if op == "barrier" else STATE},
                    ]
                ],
            ]
        )


class PlayerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.obs = Observations(Path(self.tmp.name) / "events.sqlite")
        self.addCleanup(self.obs.db.close)
        self.frame = [
            "one",
            1,
            [
                [110, "_state", STATE],
                [111, "spell_cast", {"source_guid": STATE["guid"], "spell_id": 123}],
            ],
        ]
        self.obs.accept(self.frame)
        self.display = Screen(self.obs)
        self.sdk = PlayerSDK(self.display, self.obs)

    def test_frames_and_reconnect(self):
        self.obs.accept(self.frame)
        self.assertEqual(self.obs.query(0, 2, None)[0]["seq"], 1)
        with self.assertRaisesRegex(Unavailable, "missing"):
            self.obs.accept(["one", 5, [[112, "damage", {}]]])
        with self.assertRaisesRegex(Unavailable, "unexpected"):
            self.obs.accept(["two", 1, [[112, "damage", {}]]])
        self.obs.reconnecting = True
        self.obs.accept(["one", 3, [[112, "damage", {"stale": True}]]])
        self.obs.accept(["two", 1, [[112, "damage", {}], [114, "_state", STATE]]])
        self.assertEqual(self.obs.query(0, 50, 1), [dict(seq=2, t=112, type="damage", data={})])

    def test_monitor_recovers_gap_without_losing_or_duplicating_events(self):
        display = Mock()
        damage = ["one", 4, [[113, "damage", {"hit": 2}]]]
        display.frames.return_value = iter([damage, ["one", 3, [[112, "damage", {"hit": 1}]]], damage, damage])
        monitor(display, self.obs, threading.Event())
        display.command.assert_called_once_with("/ubq 0 replay 3")
        events = self.obs.query(1, 10, None)
        self.assertEqual([row["data"]["hit"] for row in events], [1, 2])

    def test_movement_remains_observable_without_instance_coordinates(self):
        before = dict(STATE, map=1861, position=None, facing=None, moving=False, movement_starts=3, travel_yards=20)
        after = dict(before, movement_starts=4, travel_yards=21.4, in_combat=False,
                     interact_binding="INTERACTTARGET", click_to_move=True)
        before["in_combat"] = False
        display = Mock()
        sdk = PlayerSDK(display, self.obs)
        with patch.object(self.obs, "current", return_value=before), patch.object(sdk, "request", return_value=[after]):
            step = sdk.action("move.forward", .2)
            approach = sdk.interact(before)
        display.hold.assert_called_once_with("w", .2)
        display.run.assert_called_once_with("key", "F8")
        self.assertFalse(step["observed_displacement"])
        self.assertTrue(step["observed_movement"])
        self.assertAlmostEqual(step["estimated_travel_yards"], 1.4)
        self.assertTrue(approach["observed_movement"])
        self.assertEqual(approach["interact_binding"], "INTERACTTARGET")
        self.assertTrue(approach["click_to_move"])

    def test_rpc(self):
        conf = dict(
            character=STATE["name"],
            guild="guild-a",
            opening_snapshot="a" * 64,
            account_security=0,
            entrance={"x": 12, "y": 13, "radius": 2},
        )

        def reconnect(previous):
            self.assertEqual(previous, "one")
            self.obs.reconnecting = True
            self.obs.accept(["two", 1, [[self.obs.last_ms + 1000, "_state", dict(STATE, map=1861)]]])

        with server(("127.0.0.1", 0), Seat(conf, self.sdk, reconnect)) as service:
            thread = threading.Thread(target=service.serve_forever, daemon=True)
            thread.start()
            try:
                url = f"http://127.0.0.1:{service.server_port}/rpc"
                player = Player(STATE["name"], url)
                identity = player._call("race.identity", {})
                self.assertTrue(identity["at_entrance"])
                self.assertEqual(identity["sdk"], "uldir-bfa-v1")
                self.assertEqual(player.events(types=("spell_cast",))[0]["data"]["spell_id"], 123)
                mark = player._call("events.watermark", {"through_ms": 111})
                self.assertEqual(mark["last_seq"], 1)
                self.assertGreaterEqual(mark["through_ms"], 111)
                self.assertEqual(self.display.last_op, "barrier")
                with self.assertRaises(RPCError):
                    Player("Other", url)._call("race.identity", {})
                self.assertEqual(player._call("race.reconnect", {})["session_id"], "two")
                for body in (b"{", b"[]"):
                    reply = json.load(urlopen(Request(url, data=body), timeout=2))
                    self.assertIn("error", reply)
            finally:
                service.shutdown()
                thread.join(3)

    @unittest.skipUnless(HAS_LUA, "requires production Lupa wheel")
    def test_lua_sdk(self):
        self.assertEqual(self.sdk.evaluate("value=me.health(); return value"), {"result": 123})
        self.assertEqual(self.sdk.evaluate("return value+2"), {"result": 125})
        self.assertTrue(
            self.sdk.evaluate("return io==nil and os==nil and python==nil and load==nil")["result"]
        )
        for script in ("while true do end", "return require('io')", "for i=1,40 do me.state() end"):
            with self.assertRaises(ValueError):
                self.sdk.evaluate(script)
        self.assertEqual(self.sdk.evaluate("return me.name()")["result"], STATE["name"])

    @unittest.skipIf(os.name == "nt", "server stages Linux symlinks")
    def test_readonly_client_layout(self):
        root = Path(self.tmp.name)
        retail = root / "original/_retail_"
        retail.mkdir(parents=True)
        (retail / "Wow.exe").write_bytes(b"MZ")
        archive = retail.parent / "Data/data/data.000"
        archive.parent.mkdir(parents=True)
        archive.touch()
        (retail.parent / ".build.info").write_text("Version!STRING:0|Active!DEC:1\n8.3.7.35662|1\n")
        (retail / "WTF").mkdir()
        (retail / "WTF/Config.wtf").write_text("private existing user settings")
        addon = ROOT / "bfa_player/UldirPlayer"
        with self.assertRaisesRegex(ValueError, "WoW Circle SHA-256"):
            prepare(retail.parent, root / "seat", addon, "127.0.0.1")
        with patch("bfa_player.client.CIRCLE_SHA256", hashlib.sha256(b"MZ").hexdigest()):
            exe = prepare(retail.parent, root / "seat", addon, "127.0.0.1")
            self.assertEqual(prepare(retail.parent, root / "seat", addon, "127.0.0.1"), exe)
        self.assertTrue(exe.is_symlink())
        self.assertTrue((exe.parent.parent / "Data").is_symlink())
        self.assertTrue((exe.parent / "Interface/AddOns/UldirPlayer/player.lua").is_file())
        self.assertIn('SET portal "127.0.0.1"', (exe.parent / "WTF/Config.wtf").read_text())
        self.assertIn('SET playIntroMovie "8"', (exe.parent / "WTF/Config.wtf").read_text())
        self.assertEqual((retail / "WTF/Config.wtf").read_text(), "private existing user settings")


@unittest.skipUnless(HAS_LUA and HAS_PIL, "requires production display and Lua wheels")
class AddonTests(unittest.TestCase):
    def render(self):
        # Execute the actual addon under Lua 5.1, with the documented WoW UI callbacks.
        from lupa.lua51 import LuaRuntime
        from PIL import Image

        lua = LuaRuntime()
        lua.execute("""
            clock=100; second=1790000123; scripts={}; pixels={}; texture=0; SlashCmdList={}
            function GetTime() return clock end
            function GetServerTime() return second end
            function GetBuildInfo() return "8.3.7","35662" end
            function GetPhysicalScreenSize() return 1024,768 end
            function GetInstanceInfo() return "", "", 0, "", nil,nil,nil,1642 end
            function UnitPosition() return 12,13,0,1642 end
            function IsInInstance() return false end
            function GetRaidDifficultyID() return 16 end
            function UnitName(t) return t=="player" and "Justwaitm" or "Taloc" end
            function UnitGUID(t) return t=="player" and "Player-1-00000001" or "Creature-1" end
            function UnitExists(t) return t=="player" or t=="target" end
            function UnitHealth() return 123 end; UnitPower=UnitHealth; UnitHealthMax=UnitHealth
            function UnitIsDeadOrGhost() return false end; UnitAffectingCombat=UnitIsDeadOrGhost
            function GetUnitSpeed() return 0 end; GetPlayerFacing=GetUnitSpeed
            function UnitCastingInfo() end; function SpellIsTargeting() return false end
            function InCombatLockdown() return false end; function SetBinding() end
            function GetBindingAction() return "INTERACTTARGET" end
            C_CVar={GetCVarBool=function() return true end}
            C_NamePlate={GetNamePlates=function() return {} end}
            UIParent={GetEffectiveScale=function() return 1 end,GetWidth=function() return 1024 end,
                GetHeight=function() return 768 end}
            local noop=function() end
            function CreateFrame()
                return {SetFrameStrata=noop,SetScale=noop,ClearAllPoints=noop,SetPoint=noop,SetSize=noop,
                    RegisterEvent=noop,SetScript=function(_,e,f) scripts[e]=f end,
                    CreateTexture=function()
                        local i=texture; texture=texture+1
                        return {SetSize=noop,SetPoint=noop,SetColorTexture=function(_,r,g,b) pixels[i]=r*4+g*2+b end}
                    end}
            end
        """)
        lua.execute((ROOT / "bfa_player/UldirPlayer/player.lua").read_text())
        lua.execute("""
            scripts.OnEvent(nil,"PLAYER_LOGIN"); scripts.OnUpdate()
            SlashCmdList.ULDIRPLAYER("0 ready")
            second=second+1; clock=clock+1; scripts.OnUpdate()
            scripts.OnEvent(nil,"UNIT_SPELLCAST_SUCCEEDED","player","Cast-1",100780)
            SlashCmdList.ULDIRPLAYER("ab12 barrier"); clock=clock+0.15; scripts.OnUpdate()
        """)
        image = Image.new("RGB", (384, 64))
        p = lua.globals().pixels
        for i in range(192 * 32):
            value = p[i] or 0
            color = tuple(255 * ((value >> k) & 1) for k in (2, 1, 0))
            x, y = 2 * (i % 192), 2 * (i // 192)
            image.paste(color, (x, y, x + 2, y + 2))
        return image

    def test_addon_frame(self):
        image = self.render()
        sid, first, records = read_frame(image, (1, 1))
        self.assertTrue(sid.startswith(STATE["guid"]))
        self.assertGreater(first, 1)
        self.assertEqual(
            [(row[1], row[2]) for row in records],
            [
                (
                    "spell_cast",
                    {"source_guid": STATE["guid"], "spell_id": 100780, "cast_guid": "Cast-1"},
                ),
                ("_reply", {"id": "ab12", "value": {"calibrated": True}}),
            ],
        )
        image.putpixel((43, 1), (0, 0, 0))
        self.assertIsNone(read_frame(image, (1, 1)))

    @unittest.skipUnless(
        shutil.which("Xvfb") and shutil.which("xdotool") and importlib.util.find_spec("mss"),
        "requires Linux player image",
    )
    def test_real_x11_display_and_input(self):
        import ctypes as c

        # Each test reserves its own X display and renders the addon's pixels into X11.
        with subprocess.Popen(
            ["Xvfb", "-displayfd", "1", "-screen", "0", "1024x768x24", "-nolisten", "tcp"],
            stdout=subprocess.PIPE,
            text=True,
        ) as proc:
            try:
                name = ":" + proc.stdout.readline().strip()
                x = c.CDLL("libX11.so.6")

                def function(f, args, r):
                    fn = getattr(x, f)
                    fn.argtypes = args
                    fn.restype = r
                    return fn

                ptr, ul = c.c_void_p, c.c_ulong
                d = function("XOpenDisplay", [c.c_char_p], ptr)(name.encode())
                self.assertTrue(d)
                root = function("XDefaultRootWindow", [ptr], ul)(d)
                gc = function("XCreateGC", [ptr, ul, ul, ptr], ptr)(d, root, 0, None)
                select = function("XSetForeground", [ptr, ptr, ul], c.c_int)
                draw = function(
                    "XFillRectangle", [ptr, ul, ptr, c.c_int, c.c_int, c.c_uint, c.c_uint], c.c_int
                )
                img = self.render()
                for py in range(0, 64, 2):
                    for px in range(0, 384, 2):
                        r, g, b = img.getpixel((px, py))
                        select(d, gc, (r << 16) | (g << 8) | b)
                        draw(d, root, gc, px, py, 2, 2)
                function("XSync", [ptr, c.c_int], c.c_int)(d, 0)
                screen = Display(name)
                frames = screen.frames()
                try:
                    self.assertEqual(next(frames), read_frame(img, (1, 1)))
                finally:
                    frames.close()
                screen.point(50, 50, [1024, 768], 1)
                where = subprocess.check_output(
                    ["xdotool", "getmouselocation"], env=screen.env, text=True
                )
                self.assertIn("x:512 y:384", where)
                screen.command("/ubq abcd barrier")
                screen.hold("w", 0.01)
                function("XCloseDisplay", [ptr], c.c_int)(d)
            finally:
                proc.terminate()
