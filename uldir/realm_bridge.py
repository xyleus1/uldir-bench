"""Host-only connection to ordinary BfA characters and the realm's encounter journal."""

import asyncio
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
from urllib.parse import urlsplit

from wow import Player, RPCError

from .race import CompletedPull, SEATS, pull_timing_ms
from .scoreboard import MARKER, score_realm


BUILD = 35662
PAGE = 512
STATE = ("return {name=me.name(), position=me.position(), health=me.health(), "
         "power=me.power(), alive=me.alive(), auras=me.auras(), casting=me.casting()}")
# An observer sees player gameplay. Lua evaluation results, whispers, guild chat
# and private notes are not footage. Public sources may add BfA mechanic events.
PUBLIC_TYPES = {"position", "damage", "heal", "death", "resurrect_offered", "resurrected", "kill",
                "party_kill", "energize", "movement", "attack_start", "attack_failed", "dispel",
                "cast", "cast_start", "cast_done", "spell_cast", "cast_failed", "aura", "aura_added",
                "aura_removed", "boss_emote", "encounter", "combat_start", "combat_end", "relay", "target_changed"}


def opening_roster():
    path = Path(__file__).with_name("data") / "opening.jsonl"
    if not path.exists():
        path = Path(__file__).resolve().parents[1] / "historical" / "opening.jsonl"
    with path.open(encoding="utf-8") as records:
        seats = [row for line in records if (row := json.loads(line))["type"] == "seat"]
    if [row["seat"] for row in seats] != list(range(1, SEATS + 1)):
        raise ValueError("incomplete historical opening roster")
    return tuple(row["name"] for row in seats)


class RealmBridge:
    def __init__(self, guild, log, players, opening_snapshot):
        self.guild, self.log = guild, log
        self.players, self.opening_snapshot = players, opening_snapshot
        self.characters = tuple(p.character for p in players)
        self.state_queries = [STATE] * len(players)
        self.stream = None
        self.cursors = []
        self.used = False
        self.last_transition = None
        self.last_terminal_unix_ms = None
        self.tick_count = self.tick_ms = self.longest_tick = 0

    def tick_summary(self):
        if not self.tick_count:
            return None
        return {"samples": self.tick_count, "mean_ms": self.tick_ms / self.tick_count, "max_ms": self.longest_tick}

    @property
    def lease_path(self):
        return self.log.with_name(self.log.name + ".uldir-lease")

    def check_fresh_log(self, stream):
        # A copied manifest still points to a used realm if its judge log contains a pull.
        if any(row.startswith(MARKER.encode()) for row in stream):
            raise ValueError(f"{self.guild}: judge log already contains an encounter")

    async def prepare(self):
        """Verify the private client identity handshake and the fresh judge log before play."""
        self.stream = self.log.open("rb")
        self.check_fresh_log(self.stream)

        def connect(player):
            required = {"character": player.character, "guild": self.guild, "build": BUILD,
                        "opening_snapshot": self.opening_snapshot, "in_world": True,
                        "account_security": 0, "map": 1642, "at_entrance": True, "difficulty": 16}
            try:
                identity = player._call("race.identity", {})
            except RPCError as exc:
                if exc.code == -32601:
                    raise RuntimeError(f"{self.guild}: the player endpoint must be a BfA bridge with race.identity") from exc
                raise
            if not isinstance(identity, dict) or any(type(identity.get(k)) is not type(value)
                                                     or identity[k] != value for k, value in required.items()):
                raise ValueError(f"{self.guild}/{player.character}: unverified BfA opening player session")
            tail = player._call("events.query", {"last": 1})
            if not isinstance(tail, list) or len(tail) > 1:
                raise ValueError("invalid initial player event cursor")
            seq = tail[0]["seq"] if tail else 0
            if type(seq) is not int or seq < 0:
                raise ValueError("invalid initial player event sequence")
            return seq, "return me.state()" if identity.get("sdk") == "uldir-bfa-v1" else STATE

        sessions = await asyncio.gather(*(asyncio.to_thread(connect, p) for p in self.players), return_exceptions=True)
        for session in sessions:
            if isinstance(session, BaseException):
                raise session
        self.cursors = [s[0] for s in sessions]
        self.state_queries = [s[1] for s in sessions]

    def _player(self, seat):
        if type(seat) is not int or not 0 <= seat < len(self.players):
            raise ValueError("invalid player seat")
        return self.players[seat]

    async def observe(self, seat):
        player = self._player(seat)
        state, recent = await asyncio.gather(asyncio.to_thread(player.lua, self.state_queries[seat]),
                                             asyncio.to_thread(player._call, "events.query", {"last": 24}))
        return {"character": player.character, "state": state["result"], "events": recent}

    async def act(self, seat, lua):
        player = self._player(seat)
        self.used = True
        try:
            return await asyncio.to_thread(player.lua, lua)
        except RPCError as exc:
            if exc.code in (-32602, -32010):
                return {"script_errors": [exc.detail]}
            raise

    async def _next_transition(self):
        while True:
            stat = self.log.stat()
            position = self.stream.tell()
            if not os.path.samestat(stat, os.fstat(self.stream.fileno())) or stat.st_size < position:
                raise RuntimeError(f"{self.guild}: judge log was replaced or truncated during the race")
            row = self.stream.readline()
            if not row.endswith(b"\n"):
                self.stream.seek(position)
                await asyncio.sleep(0.05)
                continue
            if row.startswith(b"ULDIR_TICK "):
                sample = json.loads(row[len(b"ULDIR_TICK "):])
                self.tick_ms += sample["elapsed_ms"]
                self.tick_count += sample["ticks"]
                self.longest_tick = max(self.longest_tick, sample["max_ms"])
                continue
            if not row.startswith(MARKER.encode()):
                continue
            line = row.decode().rstrip("\r\n")
            if line == self.last_transition:
                continue
            record = json.loads(line[len(MARKER):])
            stamp = record.get("unix_ms")
            if type(stamp) is not int or stamp < 0:
                raise ValueError("update the native realm patch to provide unix_ms for the replay")
            self.last_transition = line
            return line, record, position

    def _seat_clip(self, seat, start, end):
        player = self.players[seat]
        seq = self.cursors[seat]
        # A short page can mean that the graphical client is still flushing its
        # event log. Wait for a client-observed barrier before deciding the clip is complete.
        mark = player._call("events.watermark", {"through_ms": end}, timeout=60)
        if (not isinstance(mark, dict) or type(mark.get("through_ms")) is not int
                or mark["through_ms"] < end or type(mark.get("last_seq")) is not int or mark["last_seq"] < seq):
            raise ValueError(f"{self.guild}/{player.character}: invalid end-of-pull event watermark")
        last_seq = mark["last_seq"]
        events = []
        while seq < last_seq:
            limit = min(last_seq - seq, PAGE)
            page = player.events(since=seq, limit=limit)
            if not isinstance(page, list) or not page or len(page) > limit:
                raise ValueError("incomplete player replay at the acknowledged watermark")
            for event in page:
                if type(event.get("seq")) is not int or event["seq"] != seq + 1 or type(event.get("t")) is not int:
                    raise ValueError(f"{self.guild}/{player.character}: gap in the player event stream")
                stamp = event["t"]
                if stamp > end:
                    self.cursors[seat] = seq
                    return events
                seq = event["seq"]
                if stamp < start:
                    continue
                kind = event["type"]
                if kind in PUBLIC_TYPES:
                    events.append({"elapsed_ms": stamp - start, "character": player.character,
                                   "type": kind, "data": event.get("data")})
        self.cursors[seat] = seq
        return events

    async def wait_pull(self, observe):
        """Notify the controller at the journal boundaries before collecting any footage."""
        if self.stream is None or not self.players or len(self.cursors) != len(self.players):
            raise RuntimeError("realm has not passed its entrance checks")
        # Already-committed starts belong to review, setup or replay publication.
        # Gameplay is enabled in this event-loop turn, before the seats wake.
        authorized_from = self.log.stat().st_size
        while True:
            start_line, start, offset = await self._next_transition()
            if start["state"] == "not_started":
                score_realm([start_line])
                continue
            if start["state"] != "in_progress":
                raise ValueError(f"{self.guild}: terminal encounter without an observed start")
            if offset < authorized_from:
                raise RuntimeError(f"{self.guild}: encounter began before the guild authorized its pull")
            break
        score_realm([start_line])
        self.used = True
        observe(start_line)
        while True:
            end_line, end, _ = await self._next_transition()
            same_encounter = (start["instance"], start["boss"]) == (end["instance"], end["boss"])
            if same_encounter or end["state"] != "not_started":
                break
            score_realm([end_line])  # Another boss's initialization reset.
        if not same_encounter or end["state"] not in ("done", "fail", "not_started") or end["unix_ms"] < start["unix_ms"]:
            raise ValueError(f"{self.guild}: inconsistent encounter boundaries")
        score_realm([start_line, end_line])
        self.last_terminal_unix_ms = end["unix_ms"]
        observe(end_line)
        views = await asyncio.gather(*(asyncio.to_thread(self._seat_clip, i, start["unix_ms"], end["unix_ms"])
                                       for i in range(len(self.players))), return_exceptions=True)
        for view in views:
            if isinstance(view, BaseException):
                raise view
        events = sorted((event for pov in views for event in pov), key=lambda event: event["elapsed_ms"])
        if not events:
            raise ValueError(f"{self.guild}: completed encounter has no player-visible replay events")
        return CompletedPull((start_line, end_line), tuple(events))

    def audit(self, cutoff, expected):
        """An in-review guild may never call wait_pull again. Check its journal independently."""
        if not os.path.samestat(self.log.stat(), os.fstat(self.stream.fileno())):
            raise RuntimeError(f"{self.guild}: judge log was replaced before verification")
        active = {}
        seen = set()
        finished = 0
        overtime_ms = 0

        def at_cutoff(src):
            nonlocal finished, overtime_ms
            for row in src:
                if not row.startswith(MARKER):
                    continue
                if not row.endswith("\n"):
                    raise RuntimeError(f"{self.guild}: incomplete judge record at audit")
                event = json.loads(row[len(MARKER):])
                stamp = event["unix_ms"]
                if stamp > cutoff:
                    continue
                key = (event["instance"], event["boss"])
                state = event["state"]
                identity = (*key, state, event["tick_ms"])
                if identity in seen:
                    continue
                seen.add(identity)
                if state == "in_progress":
                    active[key] = stamp
                elif key in active and state in ("fail", "not_started", "done"):
                    _, overtime = pull_timing_ms(event["boss"], active.pop(key), stamp)
                    overtime_ms += overtime
                    finished += 1
                yield row

        with self.log.open(encoding="utf-8") as journal:
            scored = score_realm(at_cutoff(journal))
        observed = {k: v for k, v in scored["lockouts"].items() if v}
        credited = {k: v for k, v in expected["lockouts"].items() if v}
        if (scored["pulls_started"] != expected["pulls_started"] or finished != expected["pulls_completed"]
                or observed != credited or overtime_ms != expected["overtime_ms"]):
            raise RuntimeError(f"{self.guild}: native journal and credited pulls differ at first clear")

    def close(self):
        if self.stream is not None:
            self.stream.close()
            self.stream = None


async def audit_cutoff(bridges, result):
    """Verify the race at the winner's realm timestamp before awarding a shared return."""
    if result["status"] == "cleared":
        cutoff = bridges[result["winner"]].last_terminal_unix_ms
        if type(cutoff) is not int:
            raise RuntimeError("winning kill has no native clock timestamp")
        await asyncio.gather(*(asyncio.to_thread(b.audit, cutoff, result["guilds"][g])
                               for g, b in bridges.items()))


def load_realms(path, guild_count):
    """Resolve one operator-owned manifest. Every guild uses the same twenty-seat roster."""
    path = Path(path)
    with path.open(encoding="utf-8") as src:
        cfg = json.load(src)
    return _load_realms(path, guild_count, cfg)


def _load_realms(path, guild_count, cfg):
    snapshot = cfg["opening_snapshot"]
    if cfg["build"] != BUILD or not isinstance(snapshot, str) or not re.fullmatch("[a-f0-9]{64}", snapshot):
        raise ValueError("expected build 35662 and the SHA-256 of the staged entrance save")
    roster = opening_roster()
    bridges, logs, endpoints = {}, set(), set()
    for i in range(guild_count):
        guild = f"guild-{i}"
        if guild not in cfg["guilds"]:
            raise ValueError(f"missing {guild} in {path}")
        info = cfg["guilds"][guild]
        log = (path.parent / info["realm_log"]).resolve(strict=True)
        stat = log.stat()
        key = (stat.st_dev, stat.st_ino)
        if not log.is_file() or key in logs:
            raise ValueError(f"{guild}: expected a distinct realm journal")
        logs.add(key)
        if "players" in info and "rpc_url" in info:
            raise ValueError(f"{guild}: choose one guild RPC endpoint or explicit per-seat endpoints")
        bindings = (info["players"] if "players" in info
                    else [{"character": name, "rpc_url": info["rpc_url"]} for name in roster])
        if tuple(row["character"] for row in bindings) != roster:
            raise ValueError(f"{guild}: players must match Method's twenty opening seats in order")
        players = []
        for row in bindings:
            url = row["rpc_url"]
            parts = urlsplit(url)
            if parts.scheme not in ("http", "https") or not parts.hostname or parts.username or parts.password:
                raise ValueError(f"{guild}: invalid private player RPC endpoint")
            binding = (url, row["character"])
            if binding in endpoints:
                raise ValueError(f"{guild}: RPC seat reused between guilds")
            endpoints.add(binding)
            players.append(Player(row["character"], url))
        bridges[guild] = RealmBridge(guild, log, players, snapshot)
    return bridges


@contextmanager
def lease_realms(source, guild_count, *, purpose=None):
    """Reserve one fresh realm per guild across workers; played saves are consumed."""
    source = Path(source)
    paths = sorted(source.glob("*.json")) if source.is_dir() else [source]
    manifests = [(path, json.loads(path.read_text(encoding="utf-8"))) for path in paths]
    manifests = [(path, cfg) for path, cfg in manifests if cfg.get("purpose") == purpose]
    if len({cfg["opening_snapshot"] for _, cfg in manifests}) > 1:
        raise ValueError("all realm pools must be restored from the same opening snapshot")
    for path, cfg in manifests:
        if source.is_dir() and len(cfg["guilds"]) < guild_count:
            continue
        bridges = _load_realms(path, guild_count, cfg)
        claims = []
        try:
            try:
                for bridge in bridges.values():
                    marker = bridge.lease_path
                    with marker.open("x") as handle:
                        claims.append(marker)
                        handle.write(f"{os.getpid()} {path.name}\n")
            except FileExistsError:
                continue
            yield bridges
            return
        finally:
            for bridge in bridges.values():
                bridge.close()
            if not any(bridge.used for bridge in bridges.values()):
                for marker in claims:
                    marker.unlink()
    raise RuntimeError(f"no fresh {guild_count}-guild realm pool available at {source}")
