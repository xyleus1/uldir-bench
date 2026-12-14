"""Exercise the private CPU game host in a disposable two-guild allocation."""

import asyncio
from collections import Counter
import json
import math
import os
from pathlib import Path
import subprocess
import time

from bfa_player.client import CIRCLE_SHA256
from wow import RPCError

from .capacity import record_capacity
from .race import SEATS
from .realm_bridge import lease_realms


PURPOSE = "capacity-rehearsal"
SECONDS = 30 * 60
INSIDE = 1861


def _configuration(path):
    config = json.loads(path.read_text(encoding="utf-8"))
    allocation = path.parent.name
    marker = path.parent / ".capacity-rehearsal"
    if (config.get("purpose") != PURPOSE or config.get("allocation") != allocation
            or not allocation.startswith("capacity-") or not marker.is_file()
            or marker.read_text(encoding="utf-8").strip() != allocation):
        raise ValueError("stage a separate disposable capacity rehearsal before issuing game input")
    if (config.get("client_sha256") != CIRCLE_SHA256
            or config.get("opening_readiness", {}).get("live_seats") != 2 * SEATS
            or set(config.get("guilds", {})) != {"guild-0", "guild-1"}):
        raise ValueError("capacity rehearsal needs two live and verified Circle guilds")
    if not _coordinates(config.get("entry_position")):
        raise ValueError("capacity rehearsal needs the native entrance position")
    return config


def _coordinates(values):
    return isinstance(values, (list, tuple)) and len(values) == 3 and all(
        type(value) in (int, float) and math.isfinite(value) for value in values)


def _docker(*args):
    return subprocess.run(["docker", *args], capture_output=True, text=True, check=True, timeout=30).stdout


def _containers(config):
    inventory = {}
    for guild, realm in config["guilds"].items():
        ids = _docker("ps", "-aq", "--filter", f"label=com.docker.compose.project={realm['project']}").splitlines()
        expected = {"mysql", "worldserver", "bnetserver", *(f"player-{i+1}" for i in range(SEATS))}
        if len(ids) != len(expected):
            raise RuntimeError(f"{guild}: expected each realm and graphical client container")
        containers = {}
        for container in json.loads(_docker("inspect", *ids)):
            service = container["Config"]["Labels"]["com.docker.compose.service"]
            state = container["State"]
            if service in containers or state["Status"] != "running" or state["OOMKilled"]:
                raise RuntimeError(f"{guild}/{service}: container stopped, out of memory, or duplicated")
            containers[service] = {"id": container["Id"], "started_at": state["StartedAt"],
                                   "restarts": container["RestartCount"]}
        if set(containers) != expected:
            raise RuntimeError(f"{guild}: missing expected game services")
        inventory[guild] = containers
    return inventory


async def _identity(bridge, seat, inside):
    client = bridge.players[seat]
    state = await asyncio.to_thread(client._call, "race.identity", {}, 5)
    expected = {"character": client.character, "guild": bridge.guild, "map": INSIDE if inside else 1642,
                "difficulty": 16, "in_world": True, "account_security": 0, "client_sha256": CIRCLE_SHA256}
    if (any(type(state.get(key)) is not type(value) or state[key] != value for key, value in expected.items())
            or not state.get("guid") or not state.get("session_id")):
        raise RuntimeError(f"{bridge.guild}/{client.character}: live identity changed")
    return {key: state[key] for key in ("guid", "session_id")}


async def _action(bridge, seat, script, entering=False):
    try:
        result = await bridge.act(seat, "return " + script)
    except RPCError as exc:
        if entering and exc.code == -32050 and exc.detail == "no fresh in-world player observation":
            return None
        raise
    errors = result.get("script_errors")
    if errors:
        if entering and errors == ["player-visible confirmation timed out"]:
            return None
        raise RuntimeError(f"{bridge.guild}/{bridge.players[seat].character}: {script}: {errors}")
    return result["result"]


async def _enter(bridge, seat, deadline):
    while time.monotonic() < deadline:
        state = await _action(bridge, seat, "me.state()", entering=True)
        if state:
            if not state.get("alive") or state["map"] not in (1642, INSIDE):
                raise RuntimeError(f"{bridge.guild}/{bridge.players[seat].character}: left the portal route")
            if state["map"] == INSIDE:
                return
            await _action(bridge, seat, "move.forward(0.4)", entering=True)
        await asyncio.sleep(.4)
    raise TimeoutError(f"{bridge.guild}/{bridge.players[seat].character}: missed the Mythic portal")


def _direction(state, entry):
    position = state.get("position") or {}
    coords = [position.get(axis) for axis in "xyz"]
    facing = state.get("facing")
    if (state.get("map") != INSIDE or state.get("difficulty") != 16 or not state.get("alive")
            or not _coordinates(coords) or type(facing) not in (int, float) or not math.isfinite(facing)
            or math.dist(coords, entry) > 12 or abs(coords[2] - entry[2]) > 4):
        raise RuntimeError("player left the safe Mythic entrance during the capacity workload")
    dx, dy = coords[0] - entry[0], coords[1] - entry[1]
    projected = dx * math.cos(facing) + dy * math.sin(facing)
    return "forward" if projected < 2 else "backward"


async def _pace(bridge, seat, entry):
    direction = _direction((await bridge.observe(seat))["state"], entry)
    moved = await _action(bridge, seat, f"move.{direction}(0.3)")
    if not moved["observed_displacement"]:
        reverse = "backward" if direction == "forward" else "forward"
        moved = await _action(bridge, seat, f"move.{reverse}(0.3)")
    if moved["map"] != INSIDE or not moved["observed_displacement"]:
        raise RuntimeError(f"{bridge.guild}/{bridge.players[seat].character}: game did not confirm ordinary movement")
    return {"guild": bridge.guild, "character": bridge.players[seat].character, "position": moved["position"]}


def _log_offset(path):
    stat = path.stat()
    return stat, stat.st_size


def _journal(path, start, prefix):
    original, position = start
    with path.open("rb") as log:
        opened = os.fstat(log.fileno())
        if not os.path.samestat(original, opened) or opened.st_size < position:
            raise RuntimeError(f"native realm journal changed during the rehearsal: {path}")
        log.seek(position)
        return [json.loads(line[len(prefix):]) for line in log if line.startswith(prefix) and line.endswith(b"\n")]


def _native_instance(bridge, start):
    expected = set(bridge.characters)
    arrivals = _journal(bridge.log, start, b"ULDIR_PLAYER ")
    entries = [entry for entry in arrivals if entry["character"] in expected and entry["map"] == INSIDE
               and entry["difficulty"] == 16 and type(entry["instance"]) is int and entry["instance"] > 0]
    instances = {entry["instance"] for entry in entries}
    if {entry["character"] for entry in entries} != expected or len(instances) != 1:
        raise RuntimeError(f"{bridge.guild}: native journal does not confirm all twenty players in one Mythic instance")
    return instances.pop()


def _native_ticks(bridge, start, instance, elapsed):
    rows = [row for row in _journal(bridge.log, start, b"ULDIR_TICK ") if row["instance"] == instance]
    ticks = sum(row["ticks"] for row in rows)
    elapsed_ms = sum(row["elapsed_ms"] for row in rows)
    # The first and last ten-second journal windows may overlap the measurement.
    if not ticks or elapsed_ms < (elapsed - 21) * 1000:
        raise RuntimeError(f"{bridge.guild}: native map ticks do not cover the 30-minute activity window")
    return {"instance": instance, "elapsed_ms": elapsed_ms, "samples": ticks, "mean_ms": elapsed_ms / ticks,
            "max_ms": max(row["max_ms"] for row in rows)}


async def _run(manifest, config, output):
    with lease_realms(manifest, 2, purpose=PURPOSE) as bridges:
        await asyncio.gather(*(bridge.prepare() for bridge in bridges.values()))
        seats = [(bridge, seat) for bridge in bridges.values() for seat in range(SEATS)]
        initial = await asyncio.gather(*(_identity(*seat, inside=False) for seat in seats))
        for i in range(0, len(initial), SEATS):
            if len({state["guid"] for state in initial[i:i+SEATS]}) != SEATS:
                raise RuntimeError("rehearsal seats must have distinct ordinary GUIDs within each guild")
        baseline = await asyncio.to_thread(_containers, config)
        docker_root = Path((await asyncio.to_thread(_docker, "info", "--format", "{{.DockerRootDir}}")).strip())
        if not docker_root.is_absolute():
            raise RuntimeError("Docker did not report a local data directory")
        disks = (manifest.parent, docker_root)
        before_entry = {guild: _log_offset(bridge.log) for guild, bridge in bridges.items()}
        entry = config["entry_position"]
        moves = Counter()
        with (output / "movements.jsonl").open("x", encoding="utf-8", buffering=1) as activity, \
             (output / "containers.jsonl").open("x", encoding="utf-8", buffering=1) as containers:
            def note_containers(state):
                containers.write(json.dumps({"unix_seconds": time.time(), "guilds": state}) + "\n")

            note_containers(baseline)
            async with record_capacity(output / "host.jsonl", disk_paths=disks):
                deadline = time.monotonic() + 180
                async with asyncio.TaskGroup() as entering:
                    for bridge, seat in seats:
                        entering.create_task(_enter(bridge, seat, deadline))
                instances = {guild: _native_instance(bridge, before_entry[guild]) for guild, bridge in bridges.items()}
                before_work = {guild: _log_offset(bridge.log) for guild, bridge in bridges.items()}
                started = time.monotonic()
                deadline = started + SECONDS
                next_status = started
                while (now := time.monotonic()) < deadline:
                    if now >= next_status:
                        current = await asyncio.gather(*(_identity(*seat, inside=True) for seat in seats))
                        health = await asyncio.to_thread(_containers, config)
                        note_containers(health)
                        if current != initial or health != baseline:
                            raise RuntimeError("ordinary login sessions or game containers restarted during the rehearsal")
                        next_status = now + 30
                    async with asyncio.TaskGroup() as pacing:
                        pending = [pacing.create_task(_pace(bridge, seat, entry)) for bridge, seat in seats]
                    for task in pending:
                        movement = task.result()
                        moves[movement["guild"], movement["character"]] += 1
                        activity.write(json.dumps({"unix_seconds": time.time(), **movement}) + "\n")
                    await asyncio.sleep(max(0, min(now + 5, deadline) - time.monotonic()))
                elapsed = time.monotonic() - started
                final = await asyncio.to_thread(_containers, config)
                note_containers(final)
                if final != baseline or await asyncio.gather(*(_identity(*seat, inside=True) for seat in seats)) != initial:
                    raise RuntimeError("ordinary login sessions or game containers restarted during the rehearsal")
                ticks = {guild: _native_ticks(bridge, before_work[guild], instances[guild], elapsed)
                         for guild, bridge in bridges.items()}
    samples = [json.loads(line) for line in (output / "host.jsonl").read_text(encoding="utf-8").splitlines()]
    cpu = [row["cpu_busy_pct"] for row in samples if "cpu_busy_pct" in row]
    memory = [row["ram_used_mib"] for row in samples if "ram_used_mib" in row]
    if not cpu or not memory or not samples[-1].get("disks") or any(
            not disk["free"] for row in samples for disk in row["disks"].values()):
        raise RuntimeError("missing CPU, memory or disk headroom evidence from the game host")
    return {"status": "passed", "workload": "ordinary movement and observations inside two Mythic instances",
            "seconds": round(elapsed, 2), "seats": len(seats), "minimum_confirmed_moves": min(moves.values()),
            "new_container_restarts": 0, "native_ticks": ticks,
            "host": {"samples": len(samples), "peak_cpu_pct": max(cpu), "peak_memory_used_mib": max(memory),
                     "disks": samples[-1]["disks"]}}


def rehearse(manifest, output):
    manifest = manifest.resolve(strict=True)
    config = _configuration(manifest)
    output = output.expanduser().resolve()
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    receipt = output / "result.json"
    try:
        result = asyncio.run(_run(manifest, config, output))
    except (Exception, KeyboardInterrupt) as error:
        result = {"status": "failed", "error": str(error)}
        if isinstance(error, ExceptionGroup):
            result["details"] = [str(cause) for cause in error.exceptions]
        receipt.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        raise RuntimeError(f"capacity rehearsal failed; see {receipt}") from error
    result.update(manifest=str(manifest), receipt=str(receipt))
    receipt.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
