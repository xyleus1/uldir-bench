"""Host-side visibility rules for one race history on a local Hugging Face msgboard."""

from argparse import Namespace
from contextlib import ExitStack, closing, redirect_stdout
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
from tempfile import NamedTemporaryFile
from threading import RLock
from time import time
from uuid import uuid4

from msgboard import db, store
from msgboard.cli import cmd_init
from msgboard.client import BoardError, Client
from msgboard.config import DB_NAME, OPERATOR_TOKEN_FILE
from msgboard.local import ThreadedServer

from .relay import RelayResult
from .replays import read_clip, store_clip


def _pack(data):
    return json.dumps(data, separators=(",", ":"), sort_keys=True, ensure_ascii=False, allow_nan=False)


def _digest(*parts):
    return sha256(_pack(parts).encode("utf-8")).hexdigest()


class RaceArchive:
    """Keep the operator credential in the host. Bind guild and generation at dispatch."""

    def __init__(self, path, arm, *, donor=None):
        if arm not in {"private", "replay", "forum"}:
            raise ValueError("unknown race arm")
        self.path = Path(path)
        self.arm = arm
        self._donor = Path(donor) if donor is not None else None
        self._lock = RLock()
        self._channels = {}

    def __enter__(self):
        self._stack = ExitStack()
        try:
            token_file = self.path / OPERATOR_TOKEN_FILE
            if not token_file.exists():
                with redirect_stdout(sys.stderr):
                    if cmd_init(Namespace(data_dir=str(self.path))) != 0:
                        raise RuntimeError("could not initialize msgboard")
            server = self._stack.enter_context(ThreadedServer(self.path))
            self._client = self._stack.enter_context(Client(server.url, token_file.read_text().strip()))
            self._channels.clear()
            self._control = self._channel("race-control")
            self._replays = self._channel("completed-pulls")
            self._forum = self._channel("findings")
            self._starts = self._channel("started-pulls")
            doc = self._client.doc(self._control)
            if doc["body"]:
                self._meta = json.loads(doc["body"])
                if self._meta["arm"] != self.arm:
                    raise ValueError("history was created for a different arm")
                if self._donor and self._meta.get("donor_sha256") != self._donor_digest():
                    raise ValueError("history was created with a different donor")
            elif self._donor:
                self._restore_public(token_file)
            else:
                self._meta = {"arm": self.arm, "history": uuid4().hex, "first": None}
                self._client.save_doc(self._control, _pack(self._meta), doc["version"])
            return self
        except BaseException:
            self._stack.close()
            raise

    def __exit__(self, *exc):
        self._stack.close()

    @property
    def first_generation(self):
        return self._meta["first"] if self._meta["first"] is not None else 1

    def _donor_digest(self):
        with self._donor.open("rb") as source:
            return file_digest(source, "sha256").hexdigest()

    def export_public(self, generation, path):
        """Freeze just the public prefix into a new SQLite file. Never copy the operating board."""
        path = Path(path)
        with self._lock:
            cutoff = self._generation(generation, writing=False)
            if cutoff is None:
                raise ValueError("seal the generation before exporting it")
            with closing(sqlite3.connect("")) as clean, closing(
                sqlite3.connect((self.path / DB_NAME).resolve().as_uri() + "?mode=ro", uri=True)
            ) as live:
                clean.execute("CREATE TABLE snapshot(version, generation, arm)")
                clean.execute("INSERT INTO snapshot VALUES (1, ?, ?)", (generation, self.arm))
                clean.execute("""CREATE TABLE public_messages(
                    id INTEGER PRIMARY KEY, feed, seq, body, reply_to, thread_id, created_at)""")
                for feed, channel in (("replays", self._replays), ("forum", self._forum)):
                    if self.arm == "private" or (feed == "forum" and self.arm != "forum"):
                        continue
                    rows = live.execute("""SELECT id,seq,body,reply_to,thread_id,created_at FROM messages
                                          WHERE channel_id=? AND seq<=? ORDER BY seq""", (channel, cutoff[feed]))
                    for mid, seq, body, parent, thread, stamp in rows:
                        record = json.loads(body)
                        record.pop("_owner", None)
                        record.pop("_pull", None)
                        if feed == "replays":
                            record.setdefault("replay_id", f"{self._meta['history']}:{seq}")
                        clean.execute("INSERT INTO public_messages VALUES (?,?,?,?,?,?,?)",
                                      (mid, feed, seq, _pack(record), parent, thread, stamp))
                clean.commit()
                # Publish only a successful backup, without replacing a previous frozen donor.
                with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
                    scratch = Path(tmp.name)
                try:
                    with closing(sqlite3.connect(scratch)) as target:
                        clean.backup(target)
                    os.link(scratch, path)
                finally:
                    scratch.unlink(missing_ok=True)
        return path

    def _restore_public(self, token_file):
        """Hydrate an empty native board in one transaction, before exposing it to any guild."""
        with closing(sqlite3.connect(self._donor.resolve().as_uri() + "?mode=ro", uri=True)) as frozen, closing(
            db.connect(self.path / DB_NAME)
        ) as target:
            frozen.execute("PRAGMA trusted_schema=OFF")
            version, generation, donor_arm = frozen.execute("SELECT version,generation,arm FROM snapshot").fetchone()
            if version != 1 or donor_arm not in {"private", "replay", "forum"}:
                raise ValueError("unsupported donor snapshot")
            self._meta = {"arm": self.arm, "history": uuid4().hex, "first": generation + 1,
                          "donor_sha256": self._donor_digest()}
            actor = store.authenticate(target, token_file.read_text().strip(), time())
            target.execute("BEGIN IMMEDIATE")
            if target.execute("SELECT 1 FROM messages LIMIT 1").fetchone():
                raise ValueError("a donor requires a fresh history")
            channels = {"replays": self._replays, "forum": self._forum}
            valid_kinds = {"replays": ("replay",), "forum": ("post", "test_request")}
            tips = {}
            for mid, feed, seq, body, parent, thread, stamp in frozen.execute(
                "SELECT id,feed,seq,body,reply_to,thread_id,created_at FROM public_messages ORDER BY id"
            ):
                if self.arm == "private" or (feed == "forum" and self.arm != "forum"):
                    continue
                record = json.loads(body)
                if (donor_arm == "private" or (feed == "forum" and donor_arm != "forum")
                        or record.get("kind") not in valid_kinds.get(feed, ())
                        or record["generation"] > generation):
                    raise ValueError("invalid public donor record")
                if feed == "replays" and self.arm != "forum":
                    record.pop("test_id", None)
                    record.pop("start_id", None)
                body = _pack(record)
                channel = channels[feed]
                # Msgboard's normal SQLite triggers populate its FTS index. Exact source ids
                # preserve native thread links and prospective test receipts across forks.
                target.execute("""INSERT INTO messages(id,channel_id,seq,sender_id,body,reply_to,
                    thread_id,request_id,payload_hash,created_at,imported) VALUES (?,?,?,?,?,?,?,?,?,?,1)""",
                    (mid, channel, seq, actor.id, body, parent, thread, f"donor-{mid}", _digest(body), stamp))
                tips[channel] = seq
            for channel, tip in tips.items():
                target.execute("UPDATE channels SET next_seq=? WHERE id=?", (tip + 1, channel))
            store.save_doc(target, actor, self._control, {"body": _pack(self._meta), "base_version": 0}, time())
            target.commit()

    def _channel(self, name):
        if name not in self._channels:
            try:
                channel = self._client.channel_id(name)
            except BoardError as err:
                if err.status != 404:
                    raise
                channel = self._client.create_channel(name, private=True)["id"]
            self._channels[name] = channel
        return self._channels[name]

    def _count(self, channel):
        return self._client.channel_info(channel)["messages"]

    def _generation(self, generation, *, writing):
        if type(generation) is not int or generation < 0:
            raise ValueError("generation must be a nonnegative integer")
        if self._meta["first"] is None:
            if generation not in (0, 1):
                raise ValueError("start with generation 0 or 1")
            doc = self._client.doc(self._control)
            meta = {**self._meta, "first": generation}
            self._client.save_doc(self._control, _pack(meta), doc["version"])
            self._meta = meta
        first = self._meta["first"]
        active = first + self._count(self._control)
        if generation < first or generation > active or (writing and generation != active):
            raise ValueError("generation is sealed or has not opened")
        if generation < active:
            row = self._client.read(self._control, after=generation-first, limit=1)["messages"][0]
            return json.loads(row["body"])
        return None

    @staticmethod
    def _owner(generation, guild):
        if not isinstance(guild, str) or not guild.strip():
            raise ValueError("guild must be a nonempty string")
        return "owner" + _digest(generation, guild)

    def _notes(self, owner):
        return self._channel("notes-" + owner[5:53])

    def _message(self, channel, record, key, reply_to=None):
        if not isinstance(key, str) or not key:
            raise ValueError("key must be a nonempty string")
        request = _digest(record["kind"], record["generation"], record["guild"], key)
        return self._client.post(channel, _pack(record), request_id=request, reply_to=reply_to)

    def note(self, generation, guild, text, *, key):
        with self._lock:
            self._generation(generation, writing=True)
            owner = self._owner(generation, guild)
            record = {"kind": "note", "generation": generation, "guild": guild,
                      "text": self._text(text), "evidence": []}
            return self._message(self._notes(owner), record, key)["id"]

    @staticmethod
    def _text(value):
        if not isinstance(value, str) or not value.strip():
            raise ValueError("text must be a nonempty string")
        return value

    def post(self, generation, guild, text, *, key, evidence=(), reply_to=None):
        return self._publish(generation, guild, key, evidence, reply_to,
                             {"kind": "post", "text": self._text(text)})

    def request_test(self, generation, guild, claim, change, prediction, *, key, evidence=(), reply_to=None):
        """Publish a prediction. A recipient can bind it to a pull at dispatch with begin()."""
        return self._publish(generation, guild, key, evidence, reply_to, {
            "kind": "test_request", "text": self._text(claim), "change": self._text(change),
            "prediction": self._text(prediction)})

    def _publish(self, generation, guild, key, evidence, reply_to, record):
        with self._lock:
            if self.arm != "forum":
                raise PermissionError("forum posts are disabled in this arm")
            self._generation(generation, writing=True)
            self._owner(generation, guild)
            evidence = tuple(dict.fromkeys(evidence))
            for ref in evidence:
                self.replay(generation, guild, ref)
            record.update(generation=generation, guild=guild, evidence=list(evidence))
            return self._message(self._forum, record, key, reply_to=reply_to)["id"]

    def _pull_tag(self, generation, guild, pull):
        if type(pull) is not int or pull < 0:
            raise ValueError("pull must be a nonnegative integer")
        return "pull" + _digest(generation, guild, pull)

    def _pull_record(self, channel, tag):
        # The native FTS index resolves a receipt without walking the pull history.
        for msg in self._client.search(tag, channel=channel, limit=1)["messages"]:
            record = json.loads(msg["body"])
            if record.get("_pull") == tag:
                return dict(record, id=msg["id"])
        return None

    def begin(self, generation, guild, pull, *, test_id=None):
        """Host records this before the first action. Unregistered pulls are permitted."""
        with self._lock:
            self._generation(generation, writing=True)
            self._owner(generation, guild)
            tag = self._pull_tag(generation, guild, pull)
            if self._pull_record(self._replays, tag):
                raise ValueError("cannot register a completed pull")
            if test_id is not None:
                if self.arm != "forum" or type(test_id) is not int:
                    raise ValueError("unknown test request")
                versions = self._client.revisions(self._forum, test_id)
                if json.loads(versions[0]["body"])["kind"] != "test_request":
                    raise ValueError("expected a test request")
            record = {"kind": "start", "generation": generation, "guild": guild, "pull": pull,
                      "_pull": tag, "test_id": test_id}
            return self._message(self._starts, record, str(pull))["id"]

    def has_public_finding(self, generation, message_id, *, test_only=False):
        """Check a reply or test target against the forum visible before the pull."""
        if self.arm != "forum" or type(message_id) is not int or not 0 < message_id <= 2**63 - 1:
            return False
        with self._lock:
            self._generation(generation, writing=False)
            try:
                revisions = self._client.revisions(self._forum, message_id)
            except BoardError as err:
                if err.status == 404:
                    return False
                raise
            record = json.loads(revisions[0]["body"])
            return record["generation"] <= generation and (not test_only or record["kind"] == "test_request")

    def has_public_test(self, generation, test_id):
        return self.has_public_finding(generation, test_id, test_only=True)

    def thread_evidence(self, generation, guild, thread_id):
        """Count the root and all visible replies. Citations identify runs, with no independence assumption."""
        unknown = "unknown visible forum thread"
        if self.arm != "forum" or type(thread_id) is not int or not 0 < thread_id <= 2**63 - 1:
            raise ValueError(unknown)
        with self._lock:
            self._owner(generation, guild)
            if self._meta["first"] is None:
                raise ValueError(unknown)
            cutoff = self._generation(generation, writing=False)
            tip = self._count(self._forum) if cutoff is None else cutoff["forum"]
            # Use msgboard's native (thread_id, seq) index. Reactions and private notes
            # are separate from these immutable, citation-validated forum messages.
            uri = (self.path / DB_NAME).resolve().as_uri() + "?mode=ro"
            with closing(sqlite3.connect(uri, uri=True)) as conn:
                posts, citations, distinct = conn.execute("""
                    WITH visible(body) AS (
                        SELECT body FROM messages WHERE id=? AND thread_id IS NULL AND channel_id=? AND seq<=?
                        UNION ALL
                        SELECT body FROM messages WHERE thread_id=? AND seq<=? AND channel_id=?
                    )
                    SELECT COUNT(*), COALESCE(SUM(json_array_length(body, '$.evidence')), 0),
                           (SELECT COUNT(DISTINCT ref.value) FROM visible, json_each(body, '$.evidence') AS ref)
                    FROM visible
                """, (thread_id, self._forum, tip, thread_id, tip, self._forum)).fetchone()
        if not posts:
            raise ValueError(unknown)
        return {"thread_id": thread_id, "posts": posts, "citations": citations, "distinct_replays": distinct}

    def finish(self, generation, guild, pull, result: RelayResult):
        """Publish one trusted terminal result. Reusing the pull with a different body conflicts."""
        return self._finish(generation, guild, pull, {
            "checkpoint": result.checkpoint, "cleared": result.cleared, "events": list(result.events)})

    def finish_raid_pull(self, generation, guild, pull, *, boss, instance, killed, checkpoint, events):
        """Store a completed server-observed pull under the archive's visibility rules."""
        clip = store_clip(self.path, events)
        return self._finish(generation, guild, pull, {
            **clip, "boss": boss, "instance": instance, "killed": killed,
            "checkpoint": checkpoint, "cleared": checkpoint == 8})

    def replay_clip(self, generation, guild, replay_id, *, start_ms=0, after=-1, limit=32):
        receipt = self.replay(generation, guild, replay_id)
        if "clip_id" not in receipt:
            raise ValueError("this replay has no raid clip")
        return read_clip(self.path, receipt, start_ms, after, limit)

    def _finish(self, generation, guild, pull, outcome):
        with self._lock:
            self._generation(generation, writing=True)
            owner = self._owner(generation, guild)
            tag = self._pull_tag(generation, guild, pull)
            start = self._pull_record(self._starts, tag)
            record = {"kind": "replay", "generation": generation, "guild": guild, "pull": pull,
                      **outcome, "_owner": owner, "_pull": tag}
            if start:
                record.update(start_id=start["id"], test_id=start["test_id"])
            msg = self._message(self._replays, record, str(pull))
            return f"{self._meta['history']}:{msg['seq']}"

    def seal(self, generation):
        """The control channel has one immutable high-water record per generation."""
        with self._lock:
            prior = self._generation(generation, writing=False)
            if prior is not None:
                return prior
            cutoff = {"generation": generation, "replays": self._count(self._replays),
                      "forum": self._count(self._forum)}
            self._client.post(self._control, _pack(cutoff), request_id=_digest("seal", generation))
            return cutoff

    def _messages(self, channel, query, before, cutoff, batch):
        if query:
            offset = 0
            while offset is not None:
                page = self._client.search(query, channel=channel, sort="newest", limit=batch, offset=offset)
                for msg in page["messages"]:
                    if (before is None or msg["id"] < before) and (cutoff is None or msg["seq"] <= cutoff):
                        yield msg
                offset = page["next_offset"]
            return
        # Native channel sequences are dense. A sealed generation can seek directly to its tip.
        top = self._count(channel) if cutoff is None else cutoff
        if before is not None:
            low, high = 0, min(top, before - 1)
            while low < high:
                mid = (low + high + 1) // 2
                msg = self._client.read(channel, after=mid - 1, limit=1)["messages"][0]
                if msg["id"] < before:
                    low = mid
                else:
                    high = mid - 1
            top = low
        while top:
            bottom = max(0, top - batch)
            page = self._client.read(channel, after=bottom, limit=top-bottom)
            yield from reversed(page["messages"])
            top = bottom

    def _recent(self, channel, query, limit, before, cutoff, *, only_owner=None, skip_owner=None):
        records = []
        for msg in self._messages(channel, query, before, cutoff, min(limit * 2, 32)):
            record = json.loads(msg["body"])
            owner = record.pop("_owner", None)
            record.pop("_pull", None)
            if (only_owner is not None and owner != only_owner) or (skip_owner is not None and owner == skip_owner):
                continue
            if record["kind"] == "replay":
                record.setdefault("replay_id", f"{self._meta['history']}:{msg['seq']}")
            if msg.get("reply_to") is not None:
                record.update(reply_to=msg["reply_to"], thread_id=msg["thread_id"])
            records.append(dict(record, id=msg["id"]))
            if len(records) == limit:
                break
        return records

    def replay(self, generation, guild, replay_id):
        """Resolve a permitted citation from the local race or its frozen ancestors."""
        with self._lock:
            cutoff = self._generation(generation, writing=False)
            owner = self._owner(generation, guild)
            match = re.fullmatch(r"[0-9a-f]{32}:([1-9][0-9]{0,17})", replay_id) if isinstance(replay_id, str) else None
            if not match:
                raise ValueError("unknown completed replay")
            seq = int(match[1])
            if cutoff and seq > cutoff["replays"]:
                raise ValueError("unknown completed replay")
            rows = self._client.read(self._replays, after=seq-1, limit=1)["messages"]
            if not rows:
                raise ValueError("unknown completed replay")
            msg = rows[0]
            row = json.loads(msg["body"])
            allowed = self.arm != "private" or row.get("_owner") == owner
            canonical = row.setdefault("replay_id", f"{self._meta['history']}:{seq}")
            if not allowed or canonical != replay_id:
                raise ValueError("unknown completed replay")
            row.pop("_owner", None)
            row.pop("_pull", None)
            return dict(row, id=msg["id"])

    def view(self, generation, guild, *, limit=12, query="", before=None, feed=None):
        """Newest first per feed. Use the oldest returned global message id as an exclusive cursor."""
        if type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("limit must be within 1..100 per feed")
        if before is not None and (type(before) is not int or before < 1):
            raise ValueError("before must be a positive message id")
        if feed not in (None, "private", "replays", "forum"):
            raise ValueError("unknown feed")
        # Treat input as search words. Agent text cannot select another msgboard channel.
        terms = " ".join(re.findall(r"\w+", query))
        with self._lock:
            cutoff = self._generation(generation, writing=False) or {}
            owner = self._owner(generation, guild)
            private = []
            if feed in (None, "private"):
                notes = self._recent(self._notes(owner), terms, limit, before, None)
                own = self._recent(self._replays, f"{owner} {terms}".strip(), limit, before,
                                   cutoff.get("replays"), only_owner=owner)
                private = sorted(notes + own, key=lambda r: -r["id"])[:limit]
            replays = (self._recent(self._replays, terms, limit, before, cutoff.get("replays"), skip_owner=owner)
                       if self.arm != "private" and feed in (None, "replays") else [])
            forum = (self._recent(self._forum, terms, limit, before, cutoff.get("forum"))
                     if self.arm == "forum" and feed in (None, "forum") else [])
            return {"private": private, "replays": replays, "forum": forum}
