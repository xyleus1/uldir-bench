"""Persistent player sessions. A finished pull opens review for that guild alone."""

import asyncio
import json
import re
from time import monotonic

from uldir.scoreboard import MARKER


SDK_REFERENCE = """BfA player Lua quick reference.
return me.state() reads your player view. return group.info() reads the visible roster.
return view.plates() lists visible nameplates. return combat.log() reads your recent combat events.
return move.forward(1) walks for one second. move.backward(seconds) and move.turn(signedSeconds)
accept up to three seconds per call. A negative turn is left. return target.name("Taloc") selects
a visible target by name. return move.approach() uses the game's Interact With Target key.
return spells.info(id) inspects an ability. spells.known(id) and spells.cooldown(id) check availability.
return spells.cast(id) casts on your current target. Inspect the confirmation or error before retrying.
return chat.raid(message) addresses your guild in this raid. return me.recover() handles a death prompt."""


PLAYER_INSTRUCTIONS = """You play one ordinary character in a twenty-player guild. Clear Mythic Uldir.
Each turn return one JSON object with an action and its arguments. Your game view is scoped to your
own character. Coordinate with other players through ordinary in-game raid chat. You keep this
session after a wipe. Every guild can read every completed pull and every public finding.

During play choose {"action":"lua","code":"..."} to use your character's Lua SDK, or
{"action":"observe"} to request another player view. Use Lua for movement, casting and raid chat.
At any time {"action":"read","document":"sdk","offset":0} opens one page of the supplied sdk,
manual, journal or abilities text. Offset is a character offset.

After a pull choose {"action":"search","feed":"private|replays|forum","query":"...", "before":123}
to page back through the feed (before and query are optional), or
{"action":"replay","replay_id":"...", "start_ms":0, "after":-1} to inspect an excerpt;
use its next_after cursor for more. Use {"action":"evidence","thread_id":123} to count distinct
replays in a forum thread. Use {"action":"post","text":"...", "evidence":["..."],"reply_to":123}
to share a finding (evidence and reply_to are optional), or {"action":"note","text":"..."} for your
guild alone. Choose {"action":"ready"} when finished reviewing. Seat 0 calls the next pull.
Other guilds keep playing while you review. Learn from observations, not just agreement."""


def reject_nonfinite(value):
    raise ValueError(f"{value} is not a JSON number")


def review_source(guild, command, result):
    """Identify the public or private evidence in an actual tool result."""
    action = command["action"]
    if action == "replay" and result["events"]:
        owner = result["guild"]
        return {"source_kind": "own_replay" if owner == guild else "other_replay",
                "source_ids": [result["replay_id"]], "source_guild": owner,
                "start_ms": result["start_ms"], "after": command.get("after", -1)}
    if action == "search" and result["rows"]:
        kind = {"forum": "forum", "private": "private", "replays": "replay_index"}[command["feed"]]
        return {"source_kind": kind, "source_ids": [row["id"] for row in result["rows"]]}
    if action == "evidence":
        return {"source_kind": "forum", "source_ids": [result["thread_id"]]}


async def finish_io(operation):
    """Finish a submitted write before closing its board or releasing its realm."""
    task = asyncio.create_task(operation)
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        result = await task
        # Give the caller a chance to record the committed action before its
        # next suspension point propagates the cancellation.
        asyncio.current_task().cancel()
        return result


class GuildPlayers:
    def __init__(self, guild, bridge, seats, archive, documents, log):
        self.guild = guild
        self.bridge = bridge
        self.seats = seats
        self.archive = archive
        self.documents = documents
        self.log = log
        self.phase = "holding"
        self.changed = asyncio.Event()
        self.ready = asyncio.Event()
        self.pull = 0
        self.replay = None
        self.cutoff = None
        self.observations = {}
        self.applied_nodes = [set() for _ in seats]
        self.cast_candidates = []
        self.confirmed_action = None

    def set_phase(self, phase):
        previous = self.changed
        end = monotonic()
        for seat in tuple(self.observations):
            self.finish_observation(seat, end)
        self.phase = phase
        self.changed = asyncio.Event()
        previous.set()

    def finish_observation(self, seat, end, response_received=False):
        observation = self.observations.pop(seat, None)
        if observation is not None:
            end = min(end, self.cutoff) if self.cutoff is not None else end
            self.log({**observation, "finished": max(end, observation["decision_started"]),
                      "response_received": response_received})

    async def play(self, pull, observe):
        self.pull = pull
        self.cast_candidates.clear()
        self.set_phase("play")

        def encounter_event(line):
            observe(line)
            if json.loads(line.removeprefix(MARKER))["state"] in ("fail", "not_started", "done"):
                self.set_phase("holding")

        completed = await self.bridge.wait_pull(encounter_event)
        if self.cast_candidates and self.confirmed_action is None:
            start = json.loads(completed.realm_lines[0].removeprefix(MARKER))["unix_ms"]
            # Match a trusted SDK return to the character's independently
            # collected event inside this server-confirmed encounter interval.
            keys = {(e.get("character"), start + e["elapsed_ms"], e.get("type"),
                     (e.get("data") or {}).get("source_guid"), (e.get("data") or {}).get("spell_id"))
                    for e in completed.events if e.get("type") in ("spell_cast", "cast_done")}
            for candidate in self.cast_candidates:
                cast = candidate["cast"]
                if (cast["character"], cast["unix_ms"], cast["type"], cast["source_guid"], cast["spell_id"]) in keys:
                    self.confirmed_action = candidate
                    break
        return completed

    def remember_cast(self, seat, decision, first_node, trace, reply, cmd, view, feedback):
        if self.confirmed_action is not None or not isinstance(feedback, dict):
            return
        # Lua can construct arbitrary return tables. Only accept the unmodified
        # result of an ordinary SDK cast and corroborate it with replay events.
        literal = re.fullmatch(r"\s*return\s+spells\.cast\(\s*(\d+)\s*\)\s*;?\s*", cmd["code"])
        result = feedback.get("result")
        if not literal or not isinstance(result, dict) or result.get("confirmed") is not True:
            return
        event = result.get("event", {})
        data = event.get("data", {})
        character = view["player"]["character"]
        guid = (view["player"].get("state") or {}).get("guid")
        if (not guid or data.get("source_guid") != guid or data.get("spell_id") != int(literal[1])
                or type(event.get("t")) is not int or event.get("type") not in ("spell_cast", "cast_done")):
            return
        for i in reversed(range(first_node, len(trace.nodes))):
            node = trace.nodes[i]
            if node.sampled and isinstance(node.message.content, str) and node.message.content.strip() == reply.strip():
                self.cast_candidates.append({"seat": seat, "node": i, "pull": self.pull, "decision": decision,
                                             "action": {"action": "lua", "code": cmd["code"]},
                                             "cast": {"character": character, "unix_ms": event["t"],
                                                      "type": event["type"], "source_guid": guid,
                                                      "spell_id": data["spell_id"]}})
                return

    async def review(self, pull, replay_id):
        self.replay = replay_id
        self.ready.clear()
        self.set_phase("review")
        try:
            await self.ready.wait()
        finally:
            if self.phase == "review":
                self.set_phase("holding")

    def _review_action(self, command, key):
        action = command["action"]
        if action == "search":
            feed = command["feed"]
            if feed not in ("private", "replays", "forum"):
                raise ValueError("choose private, replays or forum")
            before = command.get("before")
            if before is not None and (type(before) is not int or not 0 < before < 2**63):
                raise ValueError("before must be a valid message ID")
            rows = self.archive.view(1, self.guild, feed=feed, query=command.get("query", ""),
                                     before=command.get("before"), limit=6)[feed]
            return {"rows": rows, "next_before": rows[-1]["id"] if len(rows) == 6 else None}
        if action == "replay":
            return self.archive.replay_clip(1, self.guild, command["replay_id"],
                                            start_ms=command.get("start_ms", 0), after=command.get("after", -1))
        if action == "evidence":
            return self.archive.thread_evidence(1, self.guild, command["thread_id"])
        if action == "note":
            return self.archive.note(1, self.guild, command["text"], key=key)
        if action == "post":
            refs = command.get("evidence", [])
            if not isinstance(refs, list) or not all(isinstance(ref, str) for ref in refs):
                raise ValueError("evidence must be a list of visible replay IDs")
            parent = command.get("reply_to")
            if parent is not None and not self.archive.has_public_finding(1, parent):
                raise ValueError("unknown reply target")
            return self.archive.post(1, self.guild, command["text"], key=key, evidence=refs, reply_to=parent)
        raise ValueError("unknown review action")

    async def serve(self, seat, interaction):
        feedback = None
        previous_action = None
        pending_source = None
        index = 0
        while True:
            phase, changed = self.phase, self.changed
            if phase == "holding":
                await changed.wait()
                continue
            view = {"phase": phase, "pull": self.pull, "last_action": previous_action,
                    "last_action_result": feedback}
            if phase == "play":
                view["player"] = await self.bridge.observe(seat)
            else:
                view["own_replay"] = self.replay
            if changed.is_set():
                continue
            payload = json.dumps(view, ensure_ascii=False)
            start = monotonic()
            first_node = len(interaction.trace.nodes)
            if pending_source is not None:
                self.observations[seat] = {"event": "review_observation", "guild": self.guild, "seat": seat,
                                           "pull": self.pull, "phase": phase, "trace": interaction.trace.id,
                                           "decision_started": start, **pending_source}
                pending_source = None
            reply = None
            try:
                reply = await interaction.turn(payload)
            finally:
                self.finish_observation(seat, monotonic(), response_received=reply is not None and not reply.terminated)
            if reply.terminated:
                raise RuntimeError(f"{self.guild} seat {seat} lost its player interaction")
            if changed.is_set():
                feedback = "The encounter phase changed before this action was applied."
                previous_action = None
                continue
            index += 1
            pull = self.pull
            key = f"p{pull}-s{seat}-a{index}"
            action = "invalid"
            source = {}
            try:
                cmd = json.loads(reply.last_reply, parse_constant=reject_nonfinite)
                if not isinstance(cmd, dict) or not isinstance(cmd.get("action"), str):
                    raise ValueError("return a single action object")
                action = cmd["action"]
                if action == "read":
                    offset = cmd.get("offset", 0)
                    if type(offset) is not int or offset < 0:
                        raise ValueError("offset must be a nonnegative integer")
                    doc = self.documents[cmd["document"]]
                    feedback = {"text": doc[offset:offset + 4000],
                                "next_offset": offset + 4000 if offset + 4000 < len(doc) else None}
                elif phase == "play":
                    if action == "lua" and isinstance(cmd.get("code"), str):
                        feedback = await finish_io(self.bridge.act(seat, cmd["code"]))
                    elif action == "observe":
                        feedback = None
                    else:
                        raise ValueError("use lua, observe or read during play")
                elif action == "ready":
                    feedback = None
                else:
                    source = {k: cmd[k] for k in ("feed", "query", "replay_id", "start_ms", "after",
                                                   "before", "reply_to", "thread_id", "evidence") if k in cmd}
                    feedback = await finish_io(asyncio.to_thread(self._review_action, cmd, key))
                    artifact = review_source(self.guild, cmd, feedback)
                    if artifact is not None:
                        pending_source = {**artifact, "action_request": index, "source_pull": pull,
                                          "source_action": action}
                    if action in ("post", "note"):
                        source["message_id"] = feedback
                    if action == "search":
                        source["result_ids"] = [row["id"] for row in feedback["rows"]]
                    if action == "evidence":
                        source["distinct_replays"] = feedback["distinct_replays"]
            except (ValueError, KeyError, TypeError) as exc:
                feedback = {"action_error": str(exc)}
                source["action_error"] = str(exc)
            finished = monotonic()
            applied = self.cutoff is None or finished <= self.cutoff
            if applied:
                self.applied_nodes[seat].update(range(first_node, len(interaction.trace.nodes)))
                if phase == "play" and action == "lua" and "action_error" not in source:
                    self.remember_cast(seat, index, first_node, interaction.trace, reply.last_reply, cmd, view, feedback)
            self.log({"event": "seat_action", "guild": self.guild, "seat": seat, "pull": pull,
                      "phase": phase, "action": action, "decision_started": start,
                      "finished": finished, "decision": index, "trace": interaction.trace.id,
                      "applied_before_clear": applied,
                      "follows_result_of": previous_action,
                      "first_node": first_node, "end_node": len(interaction.trace.nodes), **source})
            previous_action = index
            if phase == "review" and action == "ready":
                if seat == 0:
                    self.set_phase("holding")
                    self.ready.set()
                await changed.wait()
