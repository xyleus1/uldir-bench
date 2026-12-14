"""One disposable, one-character live Taloc pull using the race recorder and public board."""
import asyncio
import json
import math
import os
from pathlib import Path
import re
from time import monotonic
from uuid import uuid4

from wow import Player, RPCError
from .forum import RaceArchive
from .realm_bridge import BUILD, RealmBridge
from .scoreboard import MARKER


def read_manifest(path):
    path = Path(path).resolve(strict=True)
    cfg = json.loads(path.read_text(encoding="utf-8"))
    if (cfg.get("purpose") != "smoke" or "guilds" in cfg or cfg.get("build") != BUILD
            or not re.fullmatch(r"[a-f0-9]{64}", cfg.get("opening_snapshot", ""))):
        raise ValueError("smoke requires a dedicated one-player build-35662 smoke manifest")
    cfg["realm_log"] = (path.parent / cfg["realm_log"]).resolve(strict=True)
    if type(cfg.get("spell_id", 100780)) is not int or cfg.get("spell_id", 100780) <= 0:
        raise ValueError("smoke spell_id must be a positive, learned attack spell ID")
    digest = cfg.get("client_sha256")
    if digest is not None and (not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest)):
        raise ValueError("invalid smoke client SHA-256")
    position = cfg.get("entry_position")
    if position is not None and (not isinstance(position, list) or len(position) != 3 or any(
            type(value) not in (int, float) or not math.isfinite(value) for value in position)):
        raise ValueError("invalid smoke entrance position")
    for step in cfg.get("route", []):
        if (step.get("action") not in ("forward", "backward", "turn")
                or type(step.get("seconds")) not in (int, float) or not 0 < abs(step["seconds"]) <= 3
                or (step["action"] != "turn" and step["seconds"] < 0)):
            raise ValueError("invalid smoke approach step")
    return cfg


async def identity(player):
    return await asyncio.to_thread(player._call, "race.identity", {})


async def wait_entry(stream, character, deadline):
    """Require a fresh server-side entry for this character and this actual instance."""
    while monotonic() < deadline:
        pos = stream.tell()
        line = stream.readline()
        if not line.endswith(b"\n"):
            stream.seek(pos)
            await asyncio.sleep(.1)
        elif line.startswith(b"ULDIR_PLAYER "):
            entry = json.loads(line[len(b"ULDIR_PLAYER "):])
            if (entry["character"] == character and entry["map"] == 1861 and entry["difficulty"] == 16
                    and type(entry["instance"]) is int and entry["instance"] > 0):
                return entry["instance"]
    raise TimeoutError("character did not enter Mythic Uldir in the private realm journal")


async def drive(bridge, player, before, cfg, entered, started, ended, trace):
    graphical = before.get("sdk") == "uldir-bfa-v1"
    entry_position = cfg.get("entry_position")
    spell_id = cfg.get("spell_id", 100780)

    async def act(code):
        if ended.is_set():
            return None
        try:
            response = await bridge.act(0, "return " + code)
        except RPCError as error:
            freshness = error.detail == "no fresh in-world player observation"
            terminal_conflict = ended.is_set() and error.detail == "another operation has control of this seat"
            if error.code != -32050 or not (freshness or terminal_conflict):
                raise
            response = {"script_errors": [error.detail]}
        if isinstance(response, dict):
            trace.append({"action": code, **response})
            if not ended.is_set():
                return response.get("result")
        return None

    def check_floor(state):
        if not graphical or not state:
            return
        if state.get("alive") is False:
            if not started.is_set():
                raise RuntimeError("ordinary player died before the Taloc pull")
            return
        if state.get("map") != 1861:
            raise RuntimeError("ordinary player left Mythic Uldir during the Taloc approach")
        position = state.get("position") or {}
        height = position.get("z")
        if entry_position is not None and isinstance(height, (int, float)) and height < entry_position[2] - 8:
            raise RuntimeError("ordinary player fell below the Taloc approach floor")

    while not entered.done() and not ended.is_set():
        movement = await act("move.forward(0.4)")
        # A movement command can lose its display reply during the loading screen.
        # Give the server entry time to arrive before sending another key hold.
        if graphical and (not movement or movement.get("map") == 1861):
            await asyncio.wait({entered}, timeout=3)
        await asyncio.sleep(.2)
    await entered

    if graphical:
        first_sample = None
        ready_by = monotonic() + 45
        while not ended.is_set():
            state = await act("me.state()")
            if state and state.get("map") == 1861 and state.get("difficulty") == 16 and state.get("alive"):
                check_floor(state)
                sample = state.get("sample_ms")
                if type(sample) is int:
                    if first_sample is not None and sample > first_sample:
                        break
                    first_sample = sample
            if monotonic() >= ready_by:
                raise TimeoutError("two fresh player observations did not arrive after the Mythic portal")
            await asyncio.sleep(.25)
        if ended.is_set():
            return
        current = await identity(player)
        if any(current.get(key) != before[key] for key in ("guid", "session_id")):
            raise ValueError("the ordinary character session changed during the Taloc approach")

    for step in cfg.get("route", []):
        if ended.is_set():
            return
        movement = await act(f"move.{step['action']}({step['seconds']})")
        if ended.is_set():
            return
        check_floor(movement)
        if graphical and not movement:
            raise RuntimeError("no player-visible reply to the staged Taloc approach input")

    selected = False
    search_steps = 0
    last_approach = None

    async def approach(state):
        nonlocal last_approach
        if state.get("moving") or (last_approach is not None and monotonic() - last_approach < 1.25):
            return
        last_approach = monotonic()
        await act("move.approach()")

    while not ended.is_set():
        state = await act("me.state()") if graphical else {}
        if graphical and not state:
            await asyncio.sleep(.25)
            continue
        check_floor(state)
        if state.get("alive") is False:
            return  # The native encounter still has to record its own terminal outcome.
        target = state.get("target")
        if (target or {}).get("name") != "Taloc":
            target = await act('target.name("Taloc")')
        if (target or {}).get("name") != "Taloc":
            if selected:
                await asyncio.sleep(.25)
                continue
            if search_steps >= 6:
                raise RuntimeError("Taloc could not be targeted from the staged approach")
            search_steps += 1
            check_floor(await act("move.forward(0.35)"))
            continue

        selected = True
        spell = await act(f"spells.info({spell_id})") if graphical else {}
        if (spell or {}).get("known") is False:
            raise RuntimeError("ordinary player does not know the configured Taloc attack")
        in_range = (spell or {}).get("target_in_range")
        if in_range is False or (graphical and in_range is None and last_approach is None):
            # Let the game's own Interact With Target steer and close the distance.
            # Once selected, a fixed forward key could walk away from a moving boss.
            await approach(state)
        else:
            during_pull = started.is_set()
            cast = await act(f"spells.cast({spell_id})") or {}
            if during_pull and cast.get("confirmed"):
                return  # The replay still has to confirm the cast within the native interval.
            event = cast.get("event") or {}
            error = (event.get("data") or {}).get("text")
            if not ended.is_set() and not error and event.get("type") == "cast_failed":
                recent = await asyncio.to_thread(player._call, "events.query", {"last": 1, "types": ["action_error"]})
                if recent and recent[0]["seq"] >= event["seq"]:
                    error = recent[0].get("data", {}).get("text")
            if error:
                error = error.casefold()
                if "behind" in error or "facing" in error or "front of" in error:
                    check_floor(await act("move.turn(-0.95)"))
                elif "range" in error or "too far" in error or "line of sight" in error:
                    await approach(state)
        await asyncio.sleep(.25)


async def qualify(cfg, output, timeout, trace):
    actor = cfg["player"]
    player = Player(actor["character"], actor["rpc_url"])
    guild, spell = cfg["guild"], cfg.get("spell_id", 100780)
    bridge = RealmBridge(guild, cfg["realm_log"], [player], cfg["opening_snapshot"])
    deadline = monotonic() + timeout
    try:
        await bridge.prepare()
        before = await identity(player)
        if not before.get("session_id") or not before.get("guid"):
            raise ValueError("ordinary player identity lacks a login session or character GUID")
        if cfg.get("client_sha256") and before.get("client_sha256") != cfg["client_sha256"]:
            raise ValueError("ordinary player session does not attest the staged Circle client")
        with cfg["realm_log"].open("rb") as observer:
            observer.seek(0, os.SEEK_END)
            started, ended = asyncio.Event(), asyncio.Event()
            def boundary(line):
                event = json.loads(line[len(MARKER):])
                if event["boss"] != "taloc":
                    raise ValueError("the first pull did not engage Taloc")
                if event["state"] == "in_progress":
                    started.set()
                else:
                    ended.set()
            async with asyncio.TaskGroup() as group:
                pull = group.create_task(bridge.wait_pull(boundary))
                entry = group.create_task(wait_entry(observer, player.character, deadline))
                driver = group.create_task(drive(bridge, player, before, cfg, entry, started, ended, trace))
                try:
                    completed = await pull
                finally:
                    driver.cancel()
            terminal = json.loads(completed.realm_lines[-1][len(MARKER):])
            if terminal["instance"] != entry.result():
                raise ValueError("Taloc was pulled in a different instance from the ordinary character")
            if terminal["state"] not in ("done", "fail"):
                raise ValueError("Taloc did not record a native kill or wipe")
            def own_cast(event):
                data = event.get("data")
                return (event["type"] == "spell_cast" and isinstance(data, dict)
                        and data.get("source_guid") == before["guid"] and data.get("spell_id") == spell)
            sample = next((e for e in completed.events if own_cast(e)), None)
            if sample is None:
                raise ValueError("the replay lacks the player's confirmed requested cast during the encounter")
            with RaceArchive(output / "board", "forum") as archive:
                killed = terminal["state"] == "done"
                ref = archive.finish_raid_pull(1, guild, 1, boss="taloc", instance=terminal["instance"],
                                               killed=killed, checkpoint=int(killed), events=completed.events)
                after = -1
                while True:
                    page = archive.replay_clip(1, "smoke-reader", ref, start_ms=sample["elapsed_ms"], after=after)
                    if any(own_cast(e) for e in page["events"]):
                        break
                    after = page["next_after"]
                    if after is None:
                        raise ValueError("a second guild could not read the observed spellcast")
            observer.seek(0, os.SEEK_END)
            await asyncio.to_thread(player._call, "race.reconnect", {}, timeout=min(timeout, 240))
            reentered = await wait_entry(observer, player.character, deadline)
            current = await identity(player)
            expected = {"character": player.character, "guid": before["guid"], "in_world": True,
                        "build": BUILD, "account_security": 0, "difficulty": 16, "map": 1861}
            if cfg.get("client_sha256"):
                expected["client_sha256"] = cfg["client_sha256"]
            if (reentered != entry.result() or not current.get("session_id")
                    or current["session_id"] == before["session_id"]
                    or any(current.get(k) != v for k, v in expected.items())):
                raise ValueError("reconnect did not return the same ordinary character to its Mythic instance")
        return {"status": "passed", "build": BUILD, "opening_snapshot": cfg["opening_snapshot"],
                **({"client_sha256": cfg["client_sha256"]} if "client_sha256" in cfg else {}),
                "character": player.character, "spell_id": spell, "boss": "taloc", "instance": reentered,
                "outcome": terminal["state"], "replay_id": ref, "events": len(completed.events),
                "reconnected": True}
    finally:
        bridge.close()


def smoke(manifest=None, timeout=600):
    if timeout <= 0:
        raise ValueError("smoke timeout must be positive")
    path = manifest or os.environ.get("ULDIR_SMOKE_MANIFEST")
    if not path:
        private = Path(os.environ.get("ULDIR_PRIVATE", "~/.local/share/uldir/fixture")).expanduser()
        path = private / "deployments/test" / os.environ.get("ULDIR_ALLOCATION", "") / "smoke.json"
    cfg = read_manifest(path)
    output = Path(os.environ.get("ULDIR_RUNS", "outputs/races")) / ("smoke-" + uuid4().hex)
    stamp = cfg["realm_log"].with_name(cfg["realm_log"].name + ".uldir-lease")
    try:
        with stamp.open("x", encoding="utf-8") as f:
            f.write(f"smoke {os.getpid()} {output}\n")
    except FileExistsError as exc:
        raise ValueError("disposable realm already reserved; stage a fresh smoke realm") from exc
    output.mkdir(parents=True)
    trace = []

    async def run():
        async with asyncio.timeout(timeout):
            return await qualify(cfg, output, timeout, trace)
    try:
        report = asyncio.run(run())
    except BaseException as exc:
        leaf = exc
        while isinstance(leaf, BaseExceptionGroup) and leaf.exceptions:
            leaf = leaf.exceptions[0]
        report = {"status": "failed", "error": f"{type(leaf).__name__}: {leaf}"}
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        raise RuntimeError(f"Taloc smoke failed; see {output / 'result.json'} ({report['error']})") from exc
    finally:
        (output / "approach.jsonl").write_text("".join(json.dumps(row) + "\n" for row in trace), encoding="utf-8")
        report["directory"] = str(output)
        (output / "result.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
