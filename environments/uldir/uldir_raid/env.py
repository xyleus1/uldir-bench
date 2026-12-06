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

from pydantic import Field
import verifiers.v1 as vf
from verifiers.v1.types import Usage

from uldir.forum import RaceArchive
from uldir.capacity import record_capacity
from uldir.race import DEFAULT_TIME_CAP, RACE_REWARD, REWARD_VERSION, SEATS, resolve_guild_count, run_race
from .harness import samples_fit_context
from .players import GuildPlayers, SDK_REFERENCE, player_instructions
from .policy_evidence import observe_policy, policy_receipt, save_action
from .taskset import FrozenRaidTask, RaidTask


class RaidConfig(vf.EnvConfig):
    scale: Literal["test", "real"] = "test"
    guild_count: int | None = Field(default=None, gt=0)
    time_cap_seconds: int = Field(default=DEFAULT_TIME_CAP, gt=0)
    difficulty: Literal["mythic"] = "mythic"
    arm: Literal["forum", "private"] = "forum"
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


def _write_receipt(path, result):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temp.replace(path)


class RaidEnv(vf.Env[RaidConfig]):
    async def run(self, task, agents):
        from uldir.realm_bridge import lease_realms

        count = resolve_guild_count(self.config.scale, self.config.guild_count)
        race_controls = {"arm": self.config.arm, "difficulty": self.config.difficulty,
                         "time_cap_seconds": self.config.time_cap_seconds}
        run_id = uuid4().hex
        out = Path(os.environ.get("ULDIR_RUNS", "outputs/races")) / run_id
        out.mkdir(parents=True)
        roots = {}
        try:
            manifest = os.environ.get("ULDIR_REALMS")
            if not manifest:
                raise RuntimeError("Set ULDIR_REALMS to the staged BfA realm manifest or fresh manifest pool.")
            docs = manuals()
            opening = await observe_policy(agents.raider.ctx)
            with (lease_realms(Path(manifest), count) as bridges,
                  RaceArchive(out / "board", self.config.arm) as archive):
                async with asyncio.TaskGroup() as preparation:
                    for bridge in bridges.values():
                        preparation.create_task(bridge.prepare())
                with (out / "events.jsonl").open("x", encoding="utf-8", buffering=1) as stream:
                    def log(record):
                        stream.write(json.dumps({"absolute_monotonic": monotonic(), **record},
                                                ensure_ascii=False, allow_nan=False) + "\n")

                    async with record_capacity(out / "host.jsonl"):
                        await self._run_players(task, agents, bridges, archive, docs, log, out, run_id, opening,
                                                roots=roots, race_controls=race_controls)
        except BaseException as exc:
            for root in roots.values():
                trace = root.trace
                if trace.rewards.pop(RACE_REWARD, None) is not None:
                    trace.drop("race could not be finalized")
            receipt = out / "result.json"
            partial = json.loads(receipt.read_text(encoding="utf-8")) if receipt.exists() else {
                "scenario": "mythic-uldir", "race_id": run_id, "scale": self.config.scale,
                "guild_count": count, "seats_per_guild": SEATS, "elapsed_seconds": None,
                "usage": race_usage([]), "policy": None, **race_controls}
            if partial.get("status") != "censored" or partial.get("reason") == "time_cap":
                partial.update(status="censored", reward=None, winner=None, training_roster_complete=None,
                               reason="operator_stop" if isinstance(exc, asyncio.CancelledError) else "infrastructure")
                _write_receipt(receipt, partial)
            logging.getLogger(__name__).warning("Uldir %s (%s). %s", run_id, partial["reason"], receipt)
            raise

    async def _run_players(self, task, agents, bridges, archive, docs, log, out, run_id, opening, *,
                           roots, race_controls):
        from uldir.realm_bridge import audit_cutoff

        crews = {}
        result = None
        stop = asyncio.Event()
        setup_slots = asyncio.Semaphore(20)
        player_task = RaidTask if opening["mode"] == "training" else FrozenRaidTask
        instructions = player_instructions(self.config.arm)
        failure = None
        closing = None
        try:
            async with AsyncExitStack() as stack:
                async def enter(guild, seat, name):
                    prompt = (f"Guild {guild}, seat {seat}, character {name}. "
                              f"Available reference documents: {', '.join(sorted(docs)) or 'none'}.\n"
                              + instructions)
                    user = "raider" if self.config.raider.runtime.type == "docker" else None
                    player = player_task(vf.TaskData(idx=task.data.idx, name="mythic-uldir", prompt=None,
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
                        kind = event["event"]
                        if kind == "pull_finished":
                            for root in roots.values():
                                root.trace.record_reward(RACE_REWARD, event["cumulative_reward"])
                        elif kind == "replay_published":
                            candidate = crews[event["guild"]].confirmed_action
                            if candidate and candidate["pull"] == event["pull"]:
                                candidate["replay_id"] = event["replay_id"]
                        elif kind == "race_started":
                            for crew in crews.values():
                                crew.cutoff = event["deadline_monotonic"]
                        elif kind in ("race_won", "race_timed_out"):
                            for crew in crews.values():
                                crew.cutoff = event["absolute_monotonic"]
                                crew.set_phase("holding")
                        log(event)

                    race = asyncio.create_task(run_race(self.config.scale, archive, play, review,
                                                       guild_count=len(bridges),
                                                       time_cap_seconds=self.config.time_cap_seconds,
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
            # The same alias can be reloaded in place. Check after the last
            # call even on an operator-stopped pilot, preserving its stop cause.
            probe_error = None
            if calls:
                try:
                    closing = await observe_policy(agents.raider.ctx)
                except Exception as exc:
                    probe_error = type(exc).__name__
            policy, evidence = policy_receipt(roots, len(bridges) * SEATS, opening, closing)
            if probe_error:
                evidence["closing_error"] = probe_error
            identity_error = failure is None and policy is None and result["status"] == "cleared"
            if identity_error:
                result.update(status="censored", reward=None, winner=None, reason="unverified_policy")
            result.update(race_id=run_id, scale=self.config.scale, scenario="mythic-uldir", usage=race_usage(calls),
                          policy=policy, policy_evidence=evidence,
                          controls={"reward_version": REWARD_VERSION,
                                    **race_controls,
                                    "sampling": agents.raider.ctx.sampling.model_dump(mode="json"),
                                    "max_concurrent_agents": self.config.max_concurrent_agents,
                                    "guild_count": len(bridges), "seats_per_guild": SEATS,
                                    "context_tokens": opening["context_tokens"], "serving_capacity": opening["capacity"]},
                          guild_count=len(bridges), seats_per_guild=SEATS,
                          opening_snapshot=next(iter(bridges.values())).opening_snapshot,
                          realm_ticks={guild: bridge.tick_summary() for guild, bridge in bridges.items()
                                       if hasattr(bridge, "tick_summary")},
                          references={name: hashlib.sha256(content.encode()).hexdigest()
                                      for name, content in docs.items()},
                          requested_models=sorted({call.model for call in calls if call.model}),
                          models=[policy["served_model"]] if policy else [], **race_controls,
                          traces={f"{guild}/{seat}": root.trace.id for (guild, seat), root in roots.items()})
            if policy is not None:
                result["action_sample"] = save_action(out, run_id, roots, crews, policy)
                if result["action_sample"]:
                    result["action_sample_sha256"] = hashlib.sha256((out / result["action_sample"]).read_bytes()).hexdigest()
            result.setdefault("elapsed_seconds", None)
            # Train on the entire roster so a partial race cannot fill a batch.
            # Frozen endpoint evaluations omit tokens.
            tokenized = any(len(node.mask) for root in roots.values() for node in root.trace.nodes)
            complete = None
            if result["reward"] is not None and tokenized:
                complete = all(not root.trace.has_error and not root.trace.is_dropped
                               and any(root.trace.nodes[i].mask.any() for i in crews[guild].applied_nodes[seat])
                               and samples_fit_context(root.trace, crews[guild].applied_nodes[seat])
                               for (guild, seat), root in roots.items())
            receipt_path = out / "result.json"
            for (guild, seat), root in roots.items():
                trace = root.trace
                trace.info["uldir_race"] = {"race_id": run_id, "guild": guild, "seat": seat,
                                            "status": result["status"], "result": str(receipt_path),
                                            "checkpoint_step": policy["checkpoint_step"] if policy else None,
                                            "adapter_version": policy["adapter_version"] if policy else None}
                if result["reward"] is None:
                    trace.drop("uncleared or interrupted race")
                else:
                    mask_unapplied(trace, crews[guild].applied_nodes[seat])
                    if complete is False:
                        trace.drop("incomplete trainable roster in this race")
                if trace.is_dropped:
                    trace.rewards.pop(RACE_REWARD, None)
            result["training_roster_complete"] = complete
            _write_receipt(receipt_path, result)
            logging.getLogger(__name__).warning("Uldir %s (%s). %s", run_id, result["status"], receipt_path)
            if identity_error:
                raise RuntimeError("raid traces did not verify the same serving policy for every seat")
