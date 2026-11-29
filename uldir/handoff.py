"""Find a two-way exchange in the real race log. Never prompt either guild to produce one."""
import json
from collections import defaultdict
from pathlib import Path


def handoff(directory):
    log = Path(directory) / "events.jsonl"
    # All IDs are assigned by the recorder. Model-provided citations do not establish exposure.
    finished, published, notes = {}, {}, {}
    received, replies, returned, recalled = (defaultdict(dict) for _ in range(4))
    with log.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.endswith("\n"):
                break
            e = json.loads(line)
            kind = e["event"]
            guild, pull = e.get("guild"), e.get("pull")
            key = guild, pull
            if kind == "pull_finished":
                finished[key] = e["killed"]
            elif kind == "replay_published" and key in finished:
                published[e["replay_id"]] = key
            elif (kind == "seat_action" and e["action"] == "note" and e["phase"] == "review"
                  and e.get("applied_before_clear") and not e.get("action_error")):
                notes[e["message_id"]] = key
            elif kind == "review_observation" and e["phase"] == "review" and e["finished"] > e["decision_started"]:
                for item in e["source_ids"]:
                    src = published.get(item)
                    if e["source_kind"] == "private" and item in notes:
                        owner, earlier = notes[item]
                        if owner == guild and earlier < pull:
                            recalled[guild][item] = {"note_id": item, "written_pull": earlier, "read_pull": pull}
                    if e["source_kind"] != "other_replay" or src is None or src[0] == guild or e.get("source_guild") != src[0]:
                        continue
                    for first, chain in replies.get((src, guild), {}).items():
                        returned[guild][first, item] = {**chain, "return_replay": item, "donor_read_pull": pull}
                    if finished[src] is False:
                        received[guild][item] = {"donor": src[0], "first_pull": src[1], "first_replay": item,
                                                 "recipient": guild, "recipient_read_pull": pull}
            elif kind == "pull_started":
                for chain in returned.pop(guild, {}).values():
                    for memory in recalled.get(guild, {}).values():
                        if (pull > chain["donor_read_pull"] and pull > memory["read_pull"]
                                and memory["written_pull"] <= chain["first_pull"] < memory["read_pull"]):
                            return {"status": "observed", **chain, "donor_retry": pull, "private_memory": memory}
                # Attribute only the next pull after the recipient read the wipe.
                for first, prior in received.pop(guild, {}).items():
                    if pull > prior["recipient_read_pull"]:
                        replies[key, prior["donor"]][first] = {**prior, "recipient_retry": pull}
    return {"status": "not_observed"}
