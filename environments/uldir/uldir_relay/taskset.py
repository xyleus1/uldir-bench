"""A native Verifiers environment, using the same adjudicator and archive as the CLI."""

import asyncio
from contextlib import AsyncExitStack
from dataclasses import replace
from hashlib import file_digest, sha256
from itertools import count
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from time import monotonic
from typing import Literal
from uuid import uuid4

from pydantic import Field
import verifiers.v1 as vf
from verifiers.v1.clients.client import ModelRoute

from training.rewards import practice_finish_seconds, race_reward
from uldir.forum import RaceArchive
from uldir.relay import resolve_relay
from .board import BoardScope, BoardTools


class RelayData(vf.TaskData):
    seed: int = 0
    replicate: int = 0
    paired_eval: bool = False


class RelayTask(vf.Task[RelayData, BoardScope]):
    board_scope: BoardScope | None = None

    async def setup(self, trace, runtime):
        if self.board_scope is not None:
            trace.state.directory = self.board_scope.directory
            trace.state.guild = self.board_scope.guild
            trace.state.generation = self.board_scope.generation


class RelayTasksetConfig(vf.TasksetConfig):
    # One native evaluation rollout per explicitly enumerated seed/replicate.
    # Training uses multiple independent stochastic rollouts per task instead.
    paired_eval: bool = False
    replicates_per_seed: int = Field(1, ge=1)


class RelayTaskset(vf.Taskset[RelayTask, RelayTasksetConfig]):
    INFINITE = True

    @classmethod
    def toolsets(cls, config):
        return [BoardTools(vf.SharedToolsetConfig())]

    def load(self):
        for i in count():
            seed, replicate = divmod(i, self.config.replicates_per_seed)
            yield RelayTask(RelayData(name=f"relay-practice-{i}", prompt=None, seed=seed,
                                      replicate=replicate, paired_eval=self.config.paired_eval))


class RelayConfig(vf.EnvConfig):
    max_concurrent_agents: int = Field(40, ge=1)
    raider: vf.AgentConfig = vf.AgentConfig(harness={"id": "null"})
    guilds: int = Field(2, ge=1)
    seats: int = Field(20, ge=3, le=20)
    pulls: int = Field(8, ge=1)
    arm: Literal["private", "replay", "forum"] = "private"
    beta: Literal[0.0, 0.1] = 0.0
    tau_seconds: float = Field(120.0, gt=0, allow_inf_nan=False)
    donor_snapshot: Path | None = None
    export_donors: Path | None = None


def decision(text):
    try:
        action = json.loads(text)
    except (ValueError, TypeError):
        return {}
    return action if isinstance(action, dict) else {}


def deposit(action, ready):
    delay = action.get("wait_ms")
    return ready + delay if type(delay) is int and 0 <= delay <= 120_000 else None


def qualify_forum_refs(archive, generation, guild, action):
    """Resolve references while this wave is still private. Old public IDs stay valid."""
    refs = action.get("evidence")
    checked = []
    if isinstance(refs, list):
        for ref in refs[:12]:
            if not isinstance(ref, str) or ref in checked:
                continue
            try:
                archive.replay(generation, guild, ref)
            except ValueError:
                continue
            checked.append(ref)
    action["evidence"] = checked
    if not archive.has_public_finding(generation, action.get("reply_to")):
        action["reply_to"] = None


def player_task(task, guild, seat, agent_user):
    role = ("left runner", "right runner", "blast handler")[seat] if seat < 3 else "raid adviser"
    prompt = (
        f"You are {guild}'s {role}, seat {seat}. Clear the relay practice encounter. "
        "Each runner sees when their own socket becomes ready, in milliseconds since pull start. "
        "Choose how long to wait after it becomes ready (0 to 120000 ms). "
        "The blast handler can handle the blast. All seats can leave notes. "
        'Return a JSON object using applicable fields: "wait_ms" (integer), "handle_blast" '
        '(boolean), "note" (private guild note), "post" (public text when the forum is open), '
        '"evidence" (visible replay IDs), or "request_test" (object with claim, change and prediction). '
        'Set "reply_to" to a visible finding ID to keep a post or test in its thread. '
        'The left runner may set "try_test_next" to a visible test request ID for the next pull. '
        'Use the board MCP search tool to find older findings or page back in one feed, and the '
        'replay tool to read a cited completed pull. Use thread_evidence to count distinct cited runs. '
        'The board updates between pulls.'
    )
    return RelayTask(RelayData(idx=task.data.idx, prompt=None, system_prompt=prompt,
                               seed=task.data.seed, agent_user=agent_user))


def paired_route(agent, task, generation, guild, seat):
    if not task.data.paired_eval:
        return None
    # Matched across visibility arms; independent pseudorandom streams per seat and recipient.
    key = f"{task.data.seed}/{task.data.replicate}/{generation}/{guild}/{seat}".encode()
    seed = int.from_bytes(sha256(key).digest()[:4], "big") % (2**31)
    sampling = agent.ctx.sampling.model_copy(update={"seed": seed})
    return ModelRoute(replace(agent.ctx, sampling=sampling))


class RelayEnv(vf.Env[RelayConfig]):
    async def setup(self, agents):
        if self.config.donor_snapshot is not None:
            agents.raider.trainable = False

    async def run(self, task, agents):
        config = self.config
        agent_user = "raider" if config.raider.runtime.type == "docker" else None
        guilds = [f"guild-{i}" for i in range(config.guilds)]
        guild_rewards = {guild: [] for guild in guilds}
        race_rewards = []
        completed = []
        rows = []
        donor_hash = donor_output = None
        if config.donor_snapshot:
            with config.donor_snapshot.open("rb") as source:
                donor_hash = file_digest(source, "sha256").hexdigest()
        with TemporaryDirectory(prefix="uldir-vf-") as work, RaceArchive(Path(work), config.arm,
                                                                        donor=config.donor_snapshot) as archive:
            generations = (archive.first_generation,) if donor_hash else (1, 2)
            for generation in generations:
                # All sessions and initial views exist before the timer starts.
                async with AsyncExitStack() as sessions:
                    roots = {}
                    for guild in guilds:
                        for seat in range(config.seats):
                            route = paired_route(agents.raider, task, generation, guild, seat)
                            player = player_task(task, guild, seat, agent_user)
                            player.board_scope = BoardScope(directory=work, generation=generation, guild=guild)
                            start = agents.raider.interaction(player, route=route)
                            roots[guild, seat] = await sessions.enter_async_context(start)
                    started = monotonic()
                    clear_times = {}
                    clear_wall_times = {}
                    wave_makespan = 0.0
                    last_wave_wall = started
                    first_pulls = {}
                    attempts = dict.fromkeys(guilds, 0)
                    checkpoints = dict.fromkeys(guilds, 0)
                    first_race_pull = None
                    stopped = set()
                    next_test = {}

                    async def seat_action(guild, seat, view):
                        if (guild, seat) in stopped:
                            return {}
                        reply = await roots[guild, seat].turn(view)
                        if reply.terminated:
                            stopped.add((guild, seat))
                            return {}
                        return decision(reply.last_reply)

                    async def guild_pull(guild, view, ready, race_start, wall_start):
                        actions = await asyncio.gather(*(seat_action(guild, s, json.dumps({
                            **view, "socket_ready_ms": ready[s] if s < 2 else None
                        })) for s in range(config.seats)))
                        left, right = deposit(actions[0], ready[0]), deposit(actions[1], ready[1])
                        result = resolve_relay(left, right, handle_blast=actions[2].get("handle_blast") is True)
                        now = monotonic()
                        race_end = practice_finish_seconds(race_start, now - wall_start, left, right)
                        return actions, result, race_end, now - started

                    for pull in range(1, config.pulls + 1):
                        active = [guild for guild in guilds if guild not in clear_times]
                        if not active:
                            break
                        wall_start = monotonic()
                        race_start = wave_makespan + wall_start - last_wave_wall
                        # Snapshot every guild before any result or note from this pull is visible.
                        views = {g: {"pull": pull, "archive": archive.view(generation, g)} for g in active}
                        for guild in active:
                            archive.begin(generation, guild, pull, test_id=next_test.pop(guild, None))
                        fixture_rng = Random(f"{task.data.seed}:{generation}:{pull}")
                        ready = [fixture_rng.randrange(1000, 9001) for _ in range(2)]
                        outcomes = await asyncio.gather(*(guild_pull(g, views[g], ready, race_start, wall_start) for g in active))
                        last_wave_wall = monotonic()
                        wave_makespan = max(outcome[2] for outcome in outcomes)
                        # The wave launched every active guild's pull before observing any result.
                        if first_race_pull is None and any(result.cleared for _, result, _, _ in outcomes):
                            first_race_pull = sum(attempts.values()) + len(active)
                        if config.arm == "forum":
                            for guild, (actions, *_) in zip(active, outcomes, strict=True):
                                requested = actions[0].get("try_test_next")
                                if archive.has_public_test(generation, requested):
                                    next_test[guild] = requested
                                for action in actions:
                                    qualify_forum_refs(archive, generation, guild, action)
                        for guild, (actions, result, elapsed, wall_elapsed) in zip(active, outcomes, strict=True):
                            archive.finish(generation, guild, pull, result)
                            attempts[guild] += 1
                            checkpoints[guild] = max(checkpoints[guild], result.checkpoint)
                            if result.cleared:
                                clear_times[guild] = elapsed
                                clear_wall_times[guild] = wall_elapsed
                                first_pulls[guild] = pull
                            for seat, action in enumerate(actions):
                                key = f"p{pull}-s{seat}"
                                note, post = action.get("note"), action.get("post")
                                if isinstance(note, str) and note.strip():
                                    archive.note(generation, guild, note[:512], key=key)
                                if config.arm == "forum":
                                    evidence = action["evidence"]
                                    if isinstance(post, str) and post.strip():
                                        archive.post(generation, guild, post[:512], key=key, evidence=evidence,
                                                     reply_to=action.get("reply_to"))
                                    test = action.get("request_test")
                                    if isinstance(test, dict) and all(isinstance(test.get(k), str) and test[k].strip()
                                                                      for k in ("claim", "change", "prediction")):
                                        archive.request_test(generation, guild, test["claim"][:512], test["change"][:512],
                                                             test["prediction"][:512], key=key, evidence=evidence,
                                                             reply_to=action.get("reply_to"))
                    wall_elapsed = monotonic() - started
                    elapsed = wave_makespan
                    for guild in guilds:
                        guild_rewards[guild].append(race_reward(
                            guild in clear_times, clear_times.get(guild, elapsed), config.tau_seconds, config.beta
                        ))
                    race_rewards.append(race_reward(bool(clear_times), min(clear_times.values(), default=elapsed),
                                                    config.tau_seconds, config.beta))
                    rows.append({"scenario": "relay-practice", "arm": config.arm, "seed": task.data.seed,
                                 "generation": generation, "pull_budget": config.pulls * config.guilds,
                                 "total_pulls": sum(attempts.values()),
                                 "best_checkpoint": max(checkpoints.values()),
                                 "cleared": bool(clear_times), "first_clear_pull": first_race_pull,
                                 "first_clear_seconds": min(clear_times.values(), default=None),
                                 "race_seconds": elapsed, "wall_seconds": wall_elapsed,
                                 "first_clear_wall_seconds": min(clear_wall_times.values(), default=None),
                                 "guilds": {g: {"pulls": attempts[g], "max_checkpoint": checkpoints[g],
                                               "first_clear_pull": first_pulls.get(g),
                                               "first_clear_seconds": clear_times.get(g),
                                               "first_clear_wall_seconds": clear_wall_times.get(g), "cleared": g in clear_times}
                                            for g in guilds}})
                for (guild, seat), interaction in roots.items():
                    completed.append((interaction.trace, guild, generation, seat))
                archive.seal(generation)
                if config.export_donors and generation == 1 and donor_hash is None:
                    config.export_donors.mkdir(parents=True, exist_ok=True)
                    donor_output = config.export_donors / f"{uuid4().hex}.sqlite"
                    archive.export_public(generation, donor_output)
        condition = [task.data.name, config.arm, config.guilds, config.seats, config.pulls, config.beta, config.tau_seconds]
        receipt = {"condition": condition, "seats": config.seats, "paired_eval": task.data.paired_eval,
                   "guild_rewards": guild_rewards, "race_rewards": race_rewards,
                   "rows": rows, "donor_hash": donor_hash, "exported_donor": str(donor_output) if donor_output else None}
        for trace, guild, generation, seat in completed:
            trace.info["uldir"] = {"guild": guild, "generation": generation, "seat": seat, "receipt": receipt}
            trace.record_reward("guild", guild_rewards[guild][generations.index(generation)])

    async def finalize(self, task, episode):
        # Episode has no general info field in this pin. Store the rows in each
        # seat's host-written receipt, with a stable id across infrastructure retries.
        for trace in episode.traces:
            receipt = trace.info["uldir"]["receipt"]
            for row in receipt["rows"]:
                donor = receipt["donor_hash"]
                replicate = f"{task.data.seed}/{task.data.replicate}" if donor else task.data.replicate
                row.update(history_id=episode.id, lineage=donor or f"seed-{task.data.seed}",
                           replicate=replicate if task.data.paired_eval else episode.id,
                           model=trace.agent.config.model)
