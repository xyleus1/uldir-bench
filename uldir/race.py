"""Run one Mythic Uldir race on independently progressing, already staged realms."""

import asyncio
from collections import defaultdict
from dataclasses import dataclass, field
import json
from time import monotonic

from .scoreboard import BOSSES, MARKER, score_realm


GUILD_COUNTS = {"test": 2, "real": 100}
SEATS = 20
DEFAULT_TIME_CAP = 7200
RACE_REWARD = "boss_progress_with_overtime"
REWARD_VERSION = "boss-progress-overtime-v1"
BASELINE_SECONDS = {
    "taloc": 415,
    "mother": 305,
    "fetid_devourer": 290,
    "zekvoz": 560,
    "vectis": 485,
    "zul": 215,
    "mythrax": 560,
    "ghuun": 535,
}


def resolve_guild_count(scale: str, guild_count: int | None = None) -> int:
    if scale not in GUILD_COUNTS:
        raise ValueError("expected test or real scale")
    if guild_count is None:
        return GUILD_COUNTS[scale]
    if type(guild_count) is not int or guild_count < 1:
        raise ValueError("guild count must be a positive integer")
    return guild_count


def pull_timing_ms(boss: str, start_ms: int, end_ms: int) -> tuple[int, int]:
    if type(start_ms) is not int or type(end_ms) is not int or not 0 <= start_ms <= end_ms:
        raise ValueError("expected ordered native millisecond timestamps")
    duration_ms = end_ms - start_ms
    return duration_ms, max(0, duration_ms - 1000 * BASELINE_SECONDS[boss])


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
    overtime_ms: int = 0
    publishing: bool = False

    def report(self):
        return {
            "pulls_started": len(self.starts),
            "pulls_completed": self.completed,
            "lockouts": {str(k): [boss for boss in BOSSES if boss in v] for k, v in self.kills.items()},
            "furthest_boss_count": max(map(len, self.kills.values()), default=0),
            "overtime_ms": self.overtime_ms,
        }


async def run_race(scale, archive, play_pull, review, *, clock=monotonic, on_event=None, stop=None,
                   guild_count=None, time_cap_seconds=None):
    """Run until an eight-boss clear, an operator stop or the experiment deadline.

    play_pull(guild, pull, observe) drives the guild's existing 20 player sessions.
    It calls observe(line) synchronously on the host loop at the start and end of the
    actual encounter, before collecting the replay. review(guild, pull, replay_id)
    owns the players' between-pull decisions and returns when they choose to retry.
    Each race needs its own fresh archive. Infrastructure failures raise.
    """
    if archive.arm not in ("forum", "private"):
        raise ValueError("expected a forum or private race archive")
    guild_count = resolve_guild_count(scale, guild_count)
    if time_cap_seconds is not None and (type(time_cap_seconds) is not int or time_cap_seconds < 1):
        raise ValueError("time cap must be a positive integer number of seconds")
    guilds = {f"guild-{i}": _Guild() for i in range(guild_count)}
    settings = {"scale": scale, "guild_count": guild_count, "seats_per_guild": SEATS,
                "arm": archive.arm, "difficulty": "mythic", "time_cap_seconds": time_cap_seconds}
    finished = asyncio.Event()
    stop = stop if stop is not None else asyncio.Event()
    winner, ended = None, None
    started = clock()
    deadline = started + time_cap_seconds if time_cap_seconds is not None else None
    timed_out = False
    best = 0
    cumulative_reward = 0.0
    ms_per_reward_point = 3_600_000 * len(guilds)

    def emit(event, guild, pull, *, at=None, **fields):
        if on_event is not None:
            stamp = clock() if at is None else at
            on_event({"event": event, "seconds": stamp - started, "absolute_monotonic": stamp,
                      "guild": guild, "pull": pull, **fields})

    def expire():
        nonlocal ended, timed_out
        if not (finished.is_set() or stop.is_set()):
            ended = deadline
            timed_out = True
            finished.set()
            emit("race_timed_out", None, None, at=deadline, reason="time_cap")

    def should_stop(stamp=None):
        if deadline is not None and (clock() if stamp is None else stamp) >= deadline:
            expire()
        return finished.is_set() or stop.is_set()

    async def watch_deadline():
        while (remaining := deadline - clock()) > 0:
            await asyncio.sleep(remaining)
        expire()

    async def run_guild(name, guild):
        nonlocal winner, ended, best, cumulative_reward
        while not should_stop():
            pull = len(guild.starts) + 1
            observed_lines = []
            encounter = None
            killed = False

            def observe(line):
                nonlocal encounter, killed, winner, ended, best, cumulative_reward
                stamp = clock()
                if should_stop(stamp):
                    return
                if not isinstance(line, str) or not line.startswith(MARKER):
                    raise ValueError("expected an operator ULDIR_EVENT")
                if line in observed_lines:
                    return
                score_realm([*observed_lines, line])  # Validate the realm's encounter sequence.
                event = json.loads(line[len(MARKER):])
                instance, boss = event["instance"], event["boss"]
                if encounter is None:
                    key = (instance, boss, event["tick_ms"])
                    if event["state"] != "in_progress" or key in guild.starts or boss in guild.kills[instance]:
                        raise ValueError("expected a fresh encounter start in this lockout")
                    encounter = instance, boss, event["unix_ms"]
                    guild.starts.add(key)
                    emit("pull_started", name, pull, at=stamp, instance=instance, boss=boss)
                else:
                    started_instance, started_boss, start_ms = encounter
                    if (len(observed_lines) != 1 or (instance, boss) != (started_instance, started_boss)
                            or event["state"] not in ("fail", "not_started", "done")):
                        raise ValueError("expected one matching terminal encounter event")
                    duration_ms, overtime_ms = pull_timing_ms(boss, start_ms, event["unix_ms"])
                    killed = event["state"] == "done"
                    boss_points = 0
                    if killed:
                        guild.kills[instance].add(boss)
                        checkpoint = len(guild.kills[instance])
                        boss_points = max(0, checkpoint - best)
                        best += boss_points
                        if checkpoint == len(BOSSES):
                            winner, ended = name, stamp
                            finished.set()
                    guild.completed += 1
                    guild.overtime_ms += overtime_ms
                    guild.publishing = True
                    current_reward = best - sum(g.overtime_ms for g in guilds.values()) / ms_per_reward_point
                    reward_delta = current_reward - cumulative_reward
                    cumulative_reward = current_reward
                    emit("pull_finished", name, pull, at=stamp, instance=instance, boss=boss, killed=killed,
                         duration_seconds=duration_ms / 1000, baseline_seconds=BASELINE_SECONDS[boss],
                         overtime_seconds=overtime_ms / 1000, boss_points=boss_points,
                         reward_delta=reward_delta, cumulative_reward=cumulative_reward)
                    if winner == name:
                        emit("race_won", name, pull, at=stamp, instance=instance, boss=boss)
                observed_lines.append(line)

            completed = await play_pull(name, pull, observe)
            if should_stop() and not guild.publishing:
                return
            if len(observed_lines) != 2 or tuple(observed_lines) != completed.realm_lines:
                raise ValueError("replay does not match the observed encounter start and finish")
            instance, boss, _ = encounter
            # The guild needs its replay before review. Other guilds can keep playing.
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
            review_start = clock()
            if should_stop(review_start):
                return
            emit("review_started", name, pull, at=review_start, replay_id=replay)
            try:
                await review(name, pull, replay)
            finally:
                review_end = ended if ended is not None else clock()
                emit("review_finished", name, pull, at=review_end, replay_id=replay,
                     duration_seconds=review_end - review_start, race_stopped=finished.is_set() or stop.is_set())

    def receipt(winning_guild):
        elapsed = time_cap_seconds if timed_out else ended - started
        standings = {name: guild.report() for name, guild in guilds.items()}
        result = {
            **settings, "scenario": "mythic-uldir",
            "status": "cleared" if winning_guild is not None else "censored", "winner": winning_guild,
            "elapsed_seconds": elapsed, "reward": cumulative_reward if winning_guild is not None else None,
            "total_pulls": sum(g["pulls_started"] for g in standings.values()),
            "furthest_boss_count": best, "guilds": standings,
        }
        if winning_guild is None:
            result["reason"] = "time_cap" if timed_out else "operator_stop"
        return result

    emit("race_started", None, None, at=started, review_observation_version=1, reward_version=REWARD_VERSION,
         deadline_monotonic=deadline, **settings)
    workers = {name: asyncio.create_task(run_guild(name, g)) for name, g in guilds.items()}
    controls = [asyncio.create_task(finished.wait()), asyncio.create_task(stop.wait())]
    if deadline is not None:
        controls.append(asyncio.create_task(watch_deadline()))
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
