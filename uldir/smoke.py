"""One disposable, one-character live Taloc pull using the race recorder and public board."""
import asyncio
import json
import os
from pathlib import Path
import re
from time import monotonic
from uuid import uuid4

from wow import Player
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


async def drive(bridge, route, spell_id, entered, ended):
    async def act(code):
        response = await bridge.act(0, "return " + code)
        return response.get("result") if isinstance(response, dict) else None

    while not entered.done() and not ended.is_set():
        await act("move.forward(0.4)")
        await asyncio.sleep(.2)
    await entered
    for step in route:
        if ended.is_set():
            return
        await act(f"move.{step['action']}({step['seconds']})")

    while not ended.is_set():
        target = await act('target.name("Taloc")')
        if isinstance(target, dict) and target.get("name") == "Taloc":
            await act("move.approach()")
            if not ended.is_set():
                await act(f"spells.cast({spell_id})")
        else:
            await act("move.forward(0.5)")
        await asyncio.sleep(.25)


async def qualify(cfg, output, timeout):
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
        with cfg["realm_log"].open("rb") as observer:
            observer.seek(0, os.SEEK_END)
            ended = asyncio.Event()
            def boundary(line):
                event = json.loads(line[len(MARKER):])
                if event["boss"] != "taloc":
                    raise ValueError("the first pull did not engage Taloc")
                if event["state"] != "in_progress":
                    ended.set()
            async with asyncio.TaskGroup() as group:
                pull = group.create_task(bridge.wait_pull(boundary))
                entry = group.create_task(wait_entry(observer, player.character, deadline))
                driver = group.create_task(drive(bridge, cfg.get("route", []), spell, entry, ended))
                try:
                    completed = await pull
                finally:
                    driver.cancel()
            terminal = json.loads(completed.realm_lines[-1][len(MARKER):])
            if terminal["instance"] != entry.result():
                raise ValueError("Taloc was pulled in a different instance from the ordinary character")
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
            if (reentered != entry.result() or not current.get("session_id")
                    or current["session_id"] == before["session_id"]
                    or any(current.get(k) != v for k, v in expected.items())):
                raise ValueError("reconnect did not return the same ordinary character to its Mythic instance")
        return {"status": "passed", "build": BUILD, "opening_snapshot": cfg["opening_snapshot"],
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

    async def run():
        async with asyncio.timeout(timeout):
            return await qualify(cfg, output, timeout)
    try:
        report = asyncio.run(run())
    except BaseException as exc:
        leaf = exc
        while isinstance(leaf, BaseExceptionGroup) and leaf.exceptions:
            leaf = leaf.exceptions[0]
        report = {"status": "failed", "error": f"{type(leaf).__name__}: {leaf}"}
        (output / "result.json").write_text(json.dumps(report), encoding="utf-8")
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        raise RuntimeError(f"Taloc smoke failed; see {output / 'result.json'} ({report['error']})") from exc
    report["directory"] = str(output)
    (output / "result.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
