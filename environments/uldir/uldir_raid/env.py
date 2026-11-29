"""One Verifiers episode owns one swarm, a fresh board and one lockout per guild."""

import asyncio
from contextlib import AsyncExitStack
import hashlib
import json
import logging
import os
from pathlib import Path
from time import monotonic
from typing import Literal
from uuid import uuid4

import verifiers.v1 as vf
from verifiers.v1.types import Usage

from uldir.forum import RaceArchive
from uldir.capacity import record_capacity
from uldir.race import GUILD_COUNTS, SEATS, run_race
from .harness import samples_fit_context
from .players import GuildPlayers, PLAYER_INSTRUCTIONS, SDK_REFERENCE
from .taskset import RaidTask


class RaidConfig(vf.EnvConfig):
    scale: Literal["test", "real"] = "test"
    max_concurrent_agents: int | None = None
    raider: vf.AgentConfig = vf.AgentConfig()


def manuals():
    root = os.environ.get("ULDIR_MANUALS")
    if not root:
        return {"sdk": SDK_REFERENCE}
    root = Path(root)
    if not root.is_dir():
        raise ValueError("ULDIR_MANUALS must point to the curated player reference directory")
    return {"sdk": SDK_REFERENCE, **{name: path.read_text(encoding="utf-8")
                                     for name in ("manual", "journal", "abilities", "sdk")
                                     if (path := root / f"{name}.txt").is_file()}}


def mask_unapplied(trace, applied):
    """Keep late replies as context. Exclude their sampled positions from every loss."""
    import numpy as np

    for i, node in enumerate(trace.nodes):
        if i in applied or not node.sampled or not node.mask.any():
            continue
        # Prime restores a branch's default loss when its explicit weights are all
        # zero. Its sampled mask also handles wholly late branches after compaction.
        trace.info.setdefault("uldir_unapplied", []).append({
            "node": i, "positions": np.flatnonzero(node.mask).tolist(), "logprobs": node.logprobs.tolist(),
        })
        node.mask = np.zeros(len(node.token_ids), dtype=bool)
        node.logprobs = np.empty(0, dtype=np.float32)


def race_usage(calls):
    values = [call.usage for call in calls if call.usage is not None]
    total = Usage.aggregate(values)
    return {"model_calls": len(calls), "calls_with_usage": len(values),
            "calls_with_cache_usage": sum(u.cached_input_tokens is not None for u in values),
            "input_tokens": total.input_tokens if total else None,
            "cached_input_tokens": total.cached_input_tokens if total else None,
            "completion_tokens": total.completion_tokens if total else None}


class RaidEnv(vf.Env[RaidConfig]):
    async def run(self, task, agents):
        from uldir.realm_bridge import lease_realms

        count = GUILD_COUNTS[self.config.scale]
        run_id = uuid4().hex
        out = Path(os.environ.get("ULDIR_RUNS", "outputs/races")) / run_id
        out.mkdir(parents=True)
        try:
            manifest = os.environ.get("ULDIR_REALMS")
            if not manifest:
                raise RuntimeError("Set ULDIR_REALMS to the staged BfA realm manifest or fresh manifest pool.")
            docs = manuals()
            with lease_realms(Path(manifest), count) as bridges, RaceArchive(out / "board", "forum") as archive:
                async with asyncio.TaskGroup() as preparation:
                    for bridge in bridges.values():
                        preparation.create_task(bridge.prepare())
                with (out / "events.jsonl").open("x", encoding="utf-8", buffering=1) as stream:
                    def log(record):
                        stream.write(json.dumps({"absolute_monotonic": monotonic(), **record},
                                                ensure_ascii=False, allow_nan=False) + "\n")

                    async with record_capacity(out / "host.jsonl"):
                        await self._run_players(task, agents, bridges, archive, docs, log, out, run_id)
        except BaseException as exc:
            receipt = out / "result.json"
            partial = json.loads(receipt.read_text(encoding="utf-8")) if receipt.exists() else {
                "scenario": "mythic-uldir", "race_id": run_id, "scale": self.config.scale,
                "guild_count": count, "seats_per_guild": SEATS, "elapsed_seconds": None,
                "usage": race_usage([])}
            if partial.get("status") != "censored":
                partial.update(status="censored", reward=None, winner=None, training_roster_complete=None,
                               reason="operator_stop" if isinstance(exc, asyncio.CancelledError) else "infrastructure")
                temp = receipt.with_suffix(".tmp")
                temp.write_text(json.dumps(partial), encoding="utf-8")
                temp.replace(receipt)
            logging.getLogger(__name__).warning("Uldir %s (%s). %s", run_id, partial["reason"], receipt)
            raise

    async def _run_players(self, task, agents, bridges, archive, docs, log, out, run_id):
        from uldir.realm_bridge import audit_cutoff

        roots = {}
        crews = {}
        result = None
        stop = asyncio.Event()
        setup_slots = asyncio.Semaphore(20)
        failure = None
        try:
            async with AsyncExitStack() as stack:
                async def enter(guild, seat, name):
                    prompt = (f"Guild {guild}, seat {seat}, character {name}. "
                              f"Available reference documents: {', '.join(sorted(docs)) or 'none'}.\n"
                              + PLAYER_INSTRUCTIONS)
                    user = "raider" if self.config.raider.runtime.type == "docker" else None
                    player = RaidTask(vf.TaskData(idx=task.data.idx, name="mythic-uldir", prompt=None,
                                                  system_prompt=prompt, agent_user=user))
                    async with setup_slots:
                        roots[guild, seat] = await stack.enter_async_context(agents.raider.interaction(player))

                async with asyncio.TaskGroup() as setup:
                    for guild, bridge in bridges.items():
                        if len(bridge.characters) != SEATS:
                            raise ValueError("every guild must bind exactly twenty characters")
                        for seat, name in enumerate(bridge.characters):
                            setup.create_task(enter(guild, seat, name))
                for guild, bridge in bridges.items():
                    seats = [roots[guild, seat] for seat in range(SEATS)]
                    crews[guild] = GuildPlayers(guild, bridge, seats, archive, docs, log)

                async def play(guild, pull, observe):
                    return await crews[guild].play(pull, observe)

                async def review(guild, pull, replay_id):
                    await crews[guild].review(pull, replay_id)

                async with asyncio.TaskGroup() as group:
                    workers = [group.create_task(crew.serve(seat, interaction))
                               for crew in crews.values() for seat, interaction in enumerate(crew.seats)]
                    def record(event):
                        if event["event"] == "race_won":
                            for crew in crews.values():
                                crew.cutoff = event["absolute_monotonic"]
                                crew.set_phase("holding")
                        log(event)

                    race = asyncio.create_task(run_race(self.config.scale, archive, play, review,
                                                       stop=stop, on_event=record))
                    try:
                        result = await asyncio.shield(race)
                        await audit_cutoff(bridges, result)
                    except asyncio.CancelledError:
                        stop.set()
                        result = await race
                        raise
                    except Exception as exc:
                        if result is None:
                            result = getattr(exc, "race_receipt", None)
                        raise
                    finally:
                        for worker in workers:
                            worker.cancel()
        except BaseException as exc:
            failure = "operator_stop" if isinstance(exc, asyncio.CancelledError) else "infrastructure"
            raise
        finally:
            # A failed SDK call or teardown must never become an optimizer sample.
            if failure is not None or result is None:
                result = dict(result or {}, status="censored", reward=None, winner=None,
                              reason=failure or "infrastructure")
            calls = [call for root in roots.values() for call in root.trace.calls]
            result.update(race_id=run_id, scale=self.config.scale, scenario="mythic-uldir", usage=race_usage(calls),
                          guild_count=len(bridges), seats_per_guild=SEATS,
                          opening_snapshot=next(iter(bridges.values())).opening_snapshot,
                          realm_ticks={guild: bridge.tick_summary() for guild, bridge in bridges.items()
                                       if hasattr(bridge, "tick_summary")},
                          references={name: hashlib.sha256(content.encode()).hexdigest()
                                      for name, content in docs.items()},
                          models=sorted({call.model for call in calls if call.model} or
                                        ({self.config.raider.model} if self.config.raider.model else set())),
                          traces={f"{guild}/{seat}": root.trace.id for (guild, seat), root in roots.items()})
            result.setdefault("elapsed_seconds", None)
            # GRPO centers over trainable traces. A missing seat would change this race's
            # weight relative to a complete race. Frozen endpoint evaluations omit tokens.
            tokenized = any(len(node.mask) for root in roots.values() for node in root.trace.nodes)
            complete = None
            if result["reward"] is not None and tokenized:
                complete = all(not root.trace.has_error and not root.trace.is_dropped
                               and any(root.trace.nodes[i].mask.any() for i in crews[guild].applied_nodes[seat])
                               and samples_fit_context(root.trace, crews[guild].applied_nodes[seat])
                               for (guild, seat), root in roots.items())
            for (guild, seat), root in roots.items():
                trace = root.trace
                trace.info["uldir_race"] = {"race_id": run_id, "guild": guild, "seat": seat,
                                            "status": result["status"], "result": str(out / "result.json")}
                if result["reward"] is None:
                    trace.drop("uncleared or interrupted race")
                else:
                    mask_unapplied(trace, crews[guild].applied_nodes[seat])
                    trace.record_reward("time_to_first_clear_hours", result["reward"])
                    if complete is False:
                        trace.drop("incomplete trainable roster in this race")
            result["training_roster_complete"] = complete
            with (out / "result.json").open("x", encoding="utf-8") as dest:
                json.dump(result, dest, ensure_ascii=False, allow_nan=False)
            logging.getLogger(__name__).warning("Uldir %s (%s). %s", run_id, result["status"], out / "result.json")
