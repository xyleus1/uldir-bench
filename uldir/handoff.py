"""Find a two-way exchange in the real race log. Never prompt either guild to produce one."""
import json
from collections import defaultdict
from pathlib import Path


def handoff(directory):
    log = Path(directory) / "events.jsonl"
    # All IDs are assigned by the recorder. Model-provided citations do not establish exposure.
    finished, published, notes = {}, {}, {}
    received = defaultdict(dict)
    replies = defaultdict(dict)
    returned = defaultdict(dict)
    recalled = defaultdict(dict)
    with log.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.endswith("\n"):
                break
            event = json.loads(line)
            kind = event["event"]
            guild, pull = event.get("guild"), event.get("pull")
            key = guild, pull
            if kind == "pull_finished":
                finished[key] = event["killed"]
            elif kind == "replay_published" and key in finished:
                published[event["replay_id"]] = key
            elif (kind == "seat_action" and event["action"] == "note" and event["phase"] == "review"
                  and event.get("applied_before_clear") and not event.get("action_error")):
                notes[event["message_id"]] = key
            elif kind == "review_observation" and event["phase"] == "review" and event["finished"] > event["decision_started"]:
                for item in event["source_ids"]:
                    source = published.get(item)
                    if event["source_kind"] == "private" and item in notes:
                        owner, earlier = notes[item]
                        if owner == guild and earlier < pull:
                            recalled[guild][item] = {"note_id": item, "written_pull": earlier, "read_pull": pull}
                    if event["source_kind"] != "other_replay" or source is None:
                        continue
                    source_guild, source_pull = source
                    if source_guild == guild or event.get("source_guild") != source_guild:
                        continue
                    for first, chain in replies.get((source, guild), {}).items():
                        returned[guild][first, item] = {**chain, "return_replay": item, "donor_read_pull": pull}
                    if finished[source] is False:
                        received[guild][item] = {"donor": source_guild, "first_pull": source_pull, "first_replay": item,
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
