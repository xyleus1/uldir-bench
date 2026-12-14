"""Character-scoped Lua SDK backed by normal game input and the addon's observation stream."""

import math
import threading
import time

from .observations import Unavailable


class PlayerSDK:
    def __init__(self, display, observations):
        self.display = display
        self.obs = observations
        self.inputs = threading.RLock()
        self.vm = None
        self.budget = threading.local()

    def remaining(self, seconds):
        deadline = getattr(self.budget, "deadline", None)
        if deadline is not None:
            seconds = min(seconds, deadline - time.monotonic())
        if seconds <= 0:
            raise ValueError("Lua action budget exhausted")
        return seconds

    def request(self, operation, argument=""):
        with self.inputs, self.obs.request() as key:
            self.obs.current()
            self.remaining(4)
            self.display.command(f"/ubq {key} {operation} {argument}".rstrip())
            return self.obs.wait(lambda: self.obs.waiters[key], self.remaining(4))

    def watermark(self, through_ms):
        if (
            type(through_ms) is not int
            or through_ms < 0
            or through_ms > time.time_ns() // 1_000_000 + 5_000
        ):
            raise ValueError("invalid replay watermark")
        deadline = time.monotonic() + 7
        while time.monotonic() < deadline:
            status, stamp, seq = self.request("barrier")
            if status.get("calibrated") and stamp > through_ms:
                return {"through_ms": stamp - 1, "last_seq": seq}
            time.sleep(0.12)
        raise Unavailable("player has not observed the end of this replay interval")

    def observed_event(self, start, predicate, seconds):
        def match():
            return next((e for e in self.obs.query(start, 1024, None) if predicate(e)), None)

        return self.obs.wait(match, self.remaining(seconds))

    @staticmethod
    def text(value, maxlen=160):
        if (
            not isinstance(value, str)
            or not value.strip()
            or len(value) > maxlen
            or any(ord(c) < 32 or c == "|" for c in value)
        ):
            raise ValueError("expected short plain game text")
        return value.strip()

    def action(self, name, *args):
        self.remaining(1)
        self.budget.calls = getattr(self.budget, "calls", 0) + 1
        if self.budget.calls > 24:
            raise ValueError("use at most 24 SDK calls per script")
        state = self.obs.current()
        if name == "me.state":
            return state
        if name in (
            "me.name",
            "me.health",
            "me.power",
            "me.alive",
            "me.position",
            "me.casting",
            "me.facing",
        ):
            return state.get(name.partition(".")[2])
        if name == "target.info":
            return state.get("target")
        if name in ("extra.info", "extra.use"):
            extra = self.request("extra")[0]
            if name == "extra.info":
                return extra
            if not extra.get("available") or len(args) not in (0, 2):
                raise ValueError("use a visible extra-action button, optionally with x and y percentages")
            if args:
                x, y = self.coordinates(*args)
            self.remaining(1)
            self.display.command("/click ExtraActionButton1")
            if args:
                self.obs.wait(lambda: self.obs.current().get("targeting"), self.remaining(2))
                self.display.point(x, y, state["viewport"], 1)
            return {"sent": True, "state": self.request("state")[0]}
        if name in ("group.info", "view.plates", "me.auras"):
            op = {"group.info": "group", "view.plates": "plates", "me.auras": "auras"}[name]
            if args and (name != "me.auras" or args not in (("helpful",), ("harmful",))):
                raise ValueError("unexpected observation arguments")
            return self.request(op, args[0] if args else "")[0]
        if name == "combat.log":
            return self.obs.query(0, 1, 50, ["cast_done", "spell_cast", "damage", "heal", "death"])
        if name in ("spells.book", "items.bag"):
            if name == "items.bag" and (
                len(args) != 2 or type(args[0]) is not int or not 0 <= args[0] <= 4
            ):
                raise ValueError("bag must be in 0..4")
            if (
                (name == "spells.book" and len(args) != 1)
                or type(args[-1]) is not int
                or not 1 <= args[-1] <= 100
            ):
                raise ValueError("use a page number in 1..100")
            return self.request("book" if name == "spells.book" else "bag", " ".join(map(str, args)))[0]
        if name == "items.use":
            if (
                len(args) != 2
                or any(type(i) is not int for i in args)
                or not 0 <= args[0] <= 4
                or not 1 <= args[1] <= 100
            ):
                raise ValueError("use a valid bag and slot")
            self.display.command("/use %d %d" % args)
            return {"sent": True, "bag": self.request("bag", f"{args[0]} {(args[1] - 1) // 8 + 1}")[0]}
        if name in ("point.click", "point.look"):
            if len(args) not in (2, 3) or name == "point.look" and len(args) != 2:
                raise ValueError("use x and y percentages and an optional click button")
            button = args[2] if len(args) == 3 else "left"
            if button not in ("left", "right"):
                raise ValueError("button must be left or right")
            x, y = self.coordinates(*args[:2])
            self.display.point(
                x, y, state["viewport"], None if name == "point.look" else 1 if button == "left" else 3
            )
            time.sleep(0.20)
            return (
                self.request("tooltip")[0]
                if name == "point.look"
                else {"sent": True, "state": self.request("state")[0]}
            )
        if name in ("spells.info", "spells.known", "spells.cooldown", "spells.cast", "spells.castAt"):
            if (
                (name == "spells.castAt" and len(args) != 3)
                or (name != "spells.castAt" and len(args) not in (1, 2))
                or type(args[0]) is not int
                or not 1 <= args[0] < 2**31
            ):
                raise ValueError("supply a numeric ability ID")
            if name == "spells.castAt":
                x, y = self.coordinates(*args[1:])
            spell = self.request("spell", str(args[0]))[0]
            if name not in ("spells.cast", "spells.castAt"):
                return (
                    spell
                    if name == "spells.info"
                    else spell.get("known" if name == "spells.known" else "cooldown")
                )
            if not spell.get("known") or not spell.get("name"):
                raise ValueError("character does not know this spell")
            if len(args) == 2 and args[1] != (state.get("target") or {}).get("guid"):
                raise ValueError("select the intended unit before casting")
            start = self.obs.seq
            self.remaining(1)
            self.display.command("/cast " + self.text(spell["name"]))
            if name == "spells.castAt":
                self.obs.wait(lambda: self.obs.current().get("targeting"), self.remaining(2))
                self.display.point(x, y, state["viewport"], 1)
            event = self.observed_event(
                start,
                lambda e: (
                    (
                        e["type"] in ("spell_cast", "cast_done", "cast_failed")
                        and e["data"].get("spell_id") == args[0]
                        and e["data"].get("source_guid") == state["guid"]
                    )
                    or e["type"] == "action_error"
                ),
                min(7, 2 + (spell.get("cast_ms") or 0) / 1000),
            )
            return {"confirmed": event["type"] in ("spell_cast", "cast_done"), "event": event}
        if name == "target.name":
            wanted = self.text(args[0], 64)
            if any(c in wanted for c in "[]/;"):
                raise ValueError("use an exact player or creature name")
            self.display.command("/targetexact " + wanted)
            return self.obs.wait(
                lambda: (
                    t
                    if (t := self.obs.current().get("target"))
                    and t["name"].casefold() == wanted.casefold()
                    else None
                ),
                self.remaining(2),
            )
        if name in ("move.forward", "move.backward", "move.turn", "move.step"):
            if name == "move.step":
                key, duration = args
            else:
                (duration,) = args
                key = name.partition(".")[2]
            if type(duration) not in (int, float) or not math.isfinite(duration):
                raise ValueError("use a finite duration in seconds")
            if key == "turn":
                key, duration = ("turnleft" if duration < 0 else "turnright"), abs(duration)
            keys = {
                "forward": "w",
                "backward": "s",
                "left": "q",
                "right": "e",
                "turnleft": "Left",
                "turnright": "Right",
            }
            if key not in keys or not 0 < duration <= 3:
                raise ValueError("choose a known direction for 0..3 seconds")
            self.display.hold(keys[key], self.remaining(duration))
            after = self.request("state")[0]
            moved = bool(
                state["map"] != after["map"]
                or state.get("position") != after.get("position")
                or state.get("facing") != after.get("facing")
            )
            return {
                "sent": True,
                "observed_displacement": moved,
                **self.movement(before=state, after=after),
                "position": after.get("position"),
                "map": after["map"],
                "difficulty": after.get("difficulty"),
                "alive": after.get("alive"),
            }
        if name in ("move.approach", "objects.use"):
            target = state.get("target")
            if not target or args and args[0] != target.get("guid"):
                raise ValueError("select a matching visible target first")
            return self.interact(state)
        if name == "me.recover":
            # The same confirmation dialogs a player uses to release or recover a corpse.
            if state.get("alive") or state.get("popup") not in ("DEATH", "RESURRECT", "RECOVER_CORPSE"):
                raise ValueError("no visible death or resurrection prompt")
            self.display.command("/click StaticPopup1Button1")
            return {"sent": True, "state": self.request("state")[0]}
        if name in ("chat.party", "chat.raid", "chat.whisper"):
            message = self.text(args[-1], 180)
            cmd = {"chat.party": "/p ", "chat.raid": "/raid ", "chat.whisper": "/w "}[name]
            if name == "chat.whisper":
                dest = self.text(args[0], 40)
                if not dest.replace("-", "").isalpha():
                    raise ValueError("expected a player name")
                cmd += dest + " "
            start = self.obs.seq
            self.display.command(cmd + message)
            event = self.observed_event(
                start,
                lambda e: (
                    e["type"] == "chat"
                    and e["data"].get("text") == message
                    and (e["data"].get("from") or "").split("-")[0] == state["name"]
                ),
                2,
            )
            return {"confirmed": True, "event": event}
        raise ValueError("unknown player SDK call")

    @staticmethod
    def coordinates(x, y):
        if any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 100 for v in (x, y)):
            raise ValueError("coordinates must be percentages in 0..100")
        return x, y

    def interact(self, before):
        self.display.run("key", "F8")
        seen = self.request("state")[0]
        return {
            "sent": True,
            **self.movement(before, seen),
            "entered_combat": seen["in_combat"] and not before["in_combat"],
            "target": seen.get("target"),
            "interact_binding": seen.get("interact_binding"),
            "click_to_move": seen.get("click_to_move"),
        }

    @staticmethod
    def movement(before, after):
        starts_before = before.get("movement_starts", 0)
        starts_after = after.get("movement_starts", starts_before)
        distance_before = before.get("travel_yards")
        distance_after = after.get("travel_yards")
        distance = None if distance_before is None or distance_after is None else max(0, distance_after - distance_before)
        return {"observed_movement": bool(after.get("moving") or starts_after > starts_before or distance),
                "estimated_travel_yards": distance}

    def evaluate(self, code):
        if not isinstance(code, str) or not code.strip() or len(code.encode()) > 12_000:
            raise ValueError("invalid Lua source")
        if not self.inputs.acquire(timeout=0.5):
            raise Unavailable("another operation has control of this seat")
        try:
            self.budget.deadline = time.monotonic() + 9
            self.budget.calls = 0
            if self.vm is None:
                self.vm = Scripts(self.action)
            return {"result": self.vm.run(code)}
        finally:
            self.budget.deadline = None
            self.inputs.release()


class Scripts:
    """Lua has bounded memory/instructions. The only host functions operate this player."""

    def __init__(self, dispatch):
        from lupa.lua54 import LuaRuntime, LuaError

        self.lua_error = LuaError

        def reject(obj, key, setting):
            raise AttributeError("host attributes are private")

        self.lua = LuaRuntime(
            unpack_returned_tuples=True,
            register_eval=False,
            register_builtins=False,
            attribute_filter=reject,
            max_memory=4 * 1024 * 1024,
        )
        self.environment = self.lua.eval("""function()
            return {math=math, table=table, string={sub=string.sub, len=string.len, lower=string.lower,
                    upper=string.upper, find=string.find}, type=type, pairs=pairs, ipairs=ipairs,
                    tostring=tostring, tonumber=tonumber, select=select, assert=assert, next=next}
            end""")()
        modules = {
            "me": "state name health power alive position auras casting facing recover",
            "group": "info",
            "target": "name info",
            "combat": "log",
            "view": "plates",
            "spells": "book info known cooldown cast castAt",
            "items": "bag use",
            "extra": "info use",
            "point": "look click",
            "move": "forward backward turn step approach",
            "objects": "use",
            "chat": "party raid whisper",
        }
        wrap = self.lua.eval("function(f) return function(...) return f(...) end end")
        for mod, names in modules.items():
            values = self.lua.table()
            for fun in names.split():

                def call(*args, method=mod + "." + fun):
                    value = dispatch(method, *args)
                    return (
                        self.lua.table_from(value, recursive=True)
                        if isinstance(value, (dict, list))
                        else value
                    )

                values[fun] = wrap(call)
            self.environment[mod] = values
        self.execute = self.lua.eval("""function(src,env)
            local block,reason=load(src,"player","t",env)
            if not block then error(reason) end
            debug.sethook(function() error("Lua instruction limit") end,"",50000)
            local ok,v=pcall(block)
            debug.sethook()
            if not ok then error(v) end
            return v
        end""")

    def run(self, code):
        try:
            result = self.execute(code, self.environment)
            return self.plain(result, 0, [0])
        except (self.lua_error, AttributeError, IndexError, TypeError) as exc:
            raise ValueError(str(exc)) from exc

    def plain(self, value, depth, budget):
        if depth > 10 or budget[0] > 4096:
            raise ValueError("Lua result exceeds size limit")
        budget[0] += 1
        if value is None or type(value) in (str, bool, int, float):
            if (
                isinstance(value, float)
                and not math.isfinite(value)
                or isinstance(value, str)
                and len(value) > 12000
            ):
                raise ValueError("invalid Lua result value")
            return value
        if not hasattr(value, "items"):
            raise ValueError("return a string, number, boolean or table")
        data = {}
        for key, v in value.items():
            if type(key) not in (int, str):
                raise ValueError("invalid Lua table key")
            data[key] = self.plain(v, depth + 1, budget)
        if data and set(data) == set(range(1, len(data) + 1)):
            return [data[i] for i in range(1, len(data) + 1)]
        if not all(isinstance(key, str) for key in data):
            raise ValueError("table must be an array or a record")
        return data
