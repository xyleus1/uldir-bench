"""Run one Mythic Uldir race on independently progressing, already staged realms."""

import asyncio
from collections import defaultdict
from dataclasses import dataclass, field
import json
from time import monotonic

from .scoreboard import BOSSES, MARKER, score_realm


GUILD_COUNTS = {"test": 2, "real": 100}
SEATS = 20


@dataclass(frozen=True)
class CompletedPull:
    """The two observed operator-log records, plus time-stamped player-visible footage."""

    realm_lines: tuple[str, ...]
    events: tuple[dict, ...]


@dataclass
class _Guild:
    starts: set = field(default_factory=set)
    completed: int = 0
    kills: dict = field(default_factory=lambda: defaultdict(set))
    publishing: bool = False

    def report(self):
        return {
            "pulls_started": len(self.starts),
            "pulls_completed": self.completed,
            "lockouts": {str(k): [boss for boss in BOSSES if boss in v] for k, v in self.kills.items()},
            "furthest_boss_count": max(map(len, self.kills.values()), default=0),
        }


async def run_race(scale, archive, play_pull, review, *, clock=monotonic, on_event=None, stop=None):
    """Run until an eight-boss clear, or return a censored receipt on an operator stop.

    play_pull(guild, pull, observe) drives the guild's existing 20 player sessions.
    It calls observe(line) synchronously on the host loop at the start and end of the
    actual encounter, before collecting the replay. review(guild, pull, replay_id)
    owns the players' between-pull decisions and returns when they choose to retry.
    Each race needs its own fresh, open forum archive. Infrastructure failures raise.
    """
    if scale not in GUILD_COUNTS or archive.arm != "forum":
        raise ValueError("expected test or real scale and a shared race forum")
    guilds = {f"guild-{i}": _Guild() for i in range(GUILD_COUNTS[scale])}
    finished = asyncio.Event()
    stop = stop if stop is not None else asyncio.Event()
    winner, ended = None, None
    started = clock()

    def emit(event, guild, pull, *, at=None, **fields):
        if on_event is not None:
            stamp = clock() if at is None else at
            on_event({"event": event, "seconds": stamp - started, "absolute_monotonic": stamp,
                      "guild": guild, "pull": pull, **fields})

    async def run_guild(name, guild):
        nonlocal winner, ended
        while not (finished.is_set() or stop.is_set()):
            pull = len(guild.starts) + 1
            observed = []
            first = None
            killed = False

            def observe(line):
                nonlocal first, killed, winner, ended
                if finished.is_set() or stop.is_set():
                    return
                if not isinstance(line, str) or not line.startswith(MARKER):
                    raise ValueError("expected an operator ULDIR_EVENT")
                if line in observed:
                    return
                stamp = clock()
                score_realm([*observed, line])  # Common validation of encounter, map, difficulty and clock.
                event = json.loads(line[len(MARKER):])
                instance, boss = event["instance"], event["boss"]
                if first is None:
                    key = (instance, boss, event["tick_ms"])
                    if event["state"] != "in_progress" or key in guild.starts or boss in guild.kills[instance]:
                        raise ValueError("expected a fresh encounter start in this lockout")
                    guild.starts.add(key)
                    first = event
                    emit("pull_started", name, pull, at=stamp, instance=instance, boss=boss)
                else:
                    if (len(observed) != 1 or (instance, boss) != (first["instance"], first["boss"])
                            or event["state"] not in ("fail", "not_started", "done")):
                        raise ValueError("expected one matching terminal encounter event")
                    killed = event["state"] == "done"
                    if killed:
                        guild.kills[instance].add(boss)
                    guild.completed += 1
                    guild.publishing = True
                    if len(guild.kills[instance]) == len(BOSSES):
                        winner, ended = name, stamp
                        finished.set()
                    emit("pull_finished", name, pull, at=stamp, instance=instance, boss=boss, killed=killed)
                    if winner == name:
                        emit("race_won", name, pull, at=stamp, instance=instance, boss=boss)
                observed.append(line)

            completed = await play_pull(name, pull, observe)
            if (finished.is_set() or stop.is_set()) and not guild.publishing:
                return
            if len(observed) != 2 or tuple(observed) != completed.realm_lines:
                raise ValueError("replay does not match the observed encounter start and finish")
            instance, boss = first["instance"], first["boss"]
            # A completed pull must be public before its own guild reviews. Other guilds
            # continue fighting while msgboard performs the write on its host thread.
            publish = asyncio.create_task(asyncio.to_thread(
                archive.finish_raid_pull, 1, name, pull, instance=instance, boss=boss, killed=killed,
                checkpoint=len(guild.kills[instance]), events=completed.events,
            ))
            try:
                replay = await asyncio.shield(publish)
            except asyncio.CancelledError:
                await publish  # Keep the archive alive until this SQLite write finishes.
                raise
            guild.publishing = False
            emit("replay_published", name, pull, replay_id=replay)
            if finished.is_set() or stop.is_set():
                return
            review_start = clock()
            emit("review_started", name, pull, at=review_start, replay_id=replay)
            try:
                await review(name, pull, replay)
            finally:
                review_end = ended if ended is not None else clock()
                emit("review_finished", name, pull, at=review_end, replay_id=replay,
                     duration_seconds=review_end - review_start, race_stopped=finished.is_set() or stop.is_set())

    def receipt(winning_guild):
        elapsed = ended - started
        standings = {name: guild.report() for name, guild in guilds.items()}
        return {
            "scenario": "mythic-uldir", "scale": scale, "guild_count": len(guilds), "seats_per_guild": SEATS,
            "status": "cleared" if winning_guild is not None else "censored", "winner": winning_guild,
            "elapsed_seconds": elapsed, "reward": -elapsed / 3600 if winning_guild is not None else None,
            "total_pulls": sum(g["pulls_started"] for g in standings.values()),
            "furthest_boss_count": max(g["furthest_boss_count"] for g in standings.values()), "guilds": standings,
        }

    emit("race_started", None, None, at=started, scale=scale, guild_count=len(guilds),
         seats_per_guild=SEATS, review_observation_version=1)
    workers = {name: asyncio.create_task(run_guild(name, g)) for name, g in guilds.items()}
    controls = [asyncio.create_task(finished.wait()), asyncio.create_task(stop.wait())]
    tasks = [*workers.values(), *controls]
    try:
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            task.result()
        if ended is None:
            ended = clock()
        finished.set()
        for name, worker in workers.items():
            # A kill or wipe already observed at cutoff still has a replay to publish.
            if not guilds[name].publishing:
                worker.cancel()
        for outcome in await asyncio.gather(*workers.values(), return_exceptions=True):
            if isinstance(outcome, BaseException) and not isinstance(outcome, asyncio.CancelledError):
                raise outcome
    except BaseException as exc:
        finished.set()
        if ended is None:
            ended = clock()
        reason = "operator_stop" if isinstance(exc, asyncio.CancelledError) else "infrastructure"
        exc.race_receipt = dict(receipt(None), reason=reason)
        raise
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    return receipt(winner)
