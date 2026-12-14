"""Ordered player-visible events. A rendered addon barrier seals the replay interval."""

from contextlib import contextmanager
import json
import sqlite3
import threading
import time
from uuid import uuid4


class Unavailable(RuntimeError):
    """Seat infrastructure is unhealthy or disconnected."""


class Observations:
    def __init__(self, database):
        self.db = sqlite3.connect(database, check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS events(seq INTEGER PRIMARY KEY, t INTEGER, kind TEXT, data TEXT)"
        )
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS cursor(slot INTEGER PRIMARY KEY, session TEXT, ordinal INTEGER)"
        )
        cursor = self.db.execute("SELECT session,ordinal FROM cursor WHERE slot=1").fetchone()
        self.session, self.ordinal = cursor or (None, 0)
        self.seq, self.last_ms = self.db.execute(
            "SELECT COALESCE(MAX(seq),0),COALESCE(MAX(t),0) FROM events"
        ).fetchone()
        self.changed = threading.Condition()
        self.state = {}
        self.tick = 0.0
        self.error = None
        self.reconnecting = False
        self.waiters = {}

    def fail(self, detail):
        with self.changed:
            self.error = str(detail)
            self.changed.notify_all()

    def accept(self, frame):
        session, first, entries = frame
        if (
            not isinstance(session, str)
            or not session
            or type(first) is not int
            or first < 1
            or not isinstance(entries, list)
            or not entries
        ):
            raise Unavailable("invalid addon frame header")
        with self.changed:
            if self.reconnecting and session == self.session:
                return
            if session != self.session:
                if self.session is not None and not self.reconnecting:
                    raise Unavailable("unexpected character session replacement")
                if first != 1:
                    raise Unavailable("missing opening display frame for new character session")
                self.session, self.ordinal = session, 0
                self.reconnecting = False
                self.state = {}
            if first > self.ordinal + 1:
                raise Unavailable("missing player display frame; replay cannot be verified")
            if first + len(entries) - 1 <= self.ordinal:
                return
            with self.db:
                for ordinal, (stamp, kind, data) in enumerate(entries, first):
                    if ordinal <= self.ordinal:
                        continue
                    if type(stamp) is not int or stamp < 0 or not isinstance(data, dict):
                        raise Unavailable("malformed addon record")
                    if stamp < self.last_ms:
                        raise Unavailable("player event clock moved backwards")
                    self.last_ms = stamp
                    self.ordinal = ordinal
                    if kind == "overflow":
                        raise Unavailable("player observation exceeded its transport capacity")
                    if kind == "_state":
                        self.state, self.tick = data, time.monotonic()
                    elif kind == "_reply":
                        if data["id"] in self.waiters:
                            self.waiters[data["id"]] = (data["value"], stamp, self.seq)
                    else:
                        self.seq += 1
                        self.db.execute(
                            "INSERT INTO events VALUES (?,?,?,?)",
                            (self.seq, stamp, kind, json.dumps(data, ensure_ascii=False)),
                        )
                self.db.execute(
                    "INSERT OR REPLACE INTO cursor VALUES (1,?,?)", (self.session, self.ordinal)
                )
            self.changed.notify_all()

    def wait(self, predicate, seconds=5):
        with self.changed:
            found = self.changed.wait_for(lambda: self.error or predicate(), timeout=seconds)
            if self.error:
                raise Unavailable(self.error)
            if not found:
                raise TimeoutError("player-visible confirmation timed out")
            return found

    def current(self):
        with self.changed:
            if self.error or not self.state or time.monotonic() - self.tick > 3:
                raise Unavailable(self.error or "no fresh in-world player observation")
            return dict(self.state)

    def query(self, since, limit, last, types=()):
        if (
            type(since) is not int
            or not 0 <= since < 2**63
            or type(limit) is not int
            or not 1 <= limit <= 1024
        ):
            raise ValueError("invalid event cursor or limit")
        if last is not None and (type(last) is not int or not 1 <= last <= 1024):
            raise ValueError("last must be in 1..1024")
        if (
            not isinstance(types, (list, tuple))
            or len(types) > 64
            or not all(isinstance(t, str) for t in types)
        ):
            raise ValueError("invalid event types")
        sql = "SELECT seq,t,kind,data FROM events WHERE seq>?"
        args = [since]
        if types:
            sql += " AND kind IN (" + ",".join("?" for _ in types) + ")"
            args.extend(types)
        newest_first = last is not None
        order = "DESC" if newest_first else "ASC"
        args.append(last if newest_first else limit)
        sql += f" ORDER BY seq {order} LIMIT ?"
        with self.changed:
            if self.error:
                raise Unavailable(self.error)
            rows = self.db.execute(sql, args).fetchall()
        if newest_first:
            rows.reverse()
        return [
            dict(seq=seq, t=stamp, type=kind, data=json.loads(data))
            for seq, stamp, kind, data in rows
        ]

    @contextmanager
    def request(self):
        nonce = uuid4().hex
        with self.changed:
            self.waiters[nonce] = None
        try:
            yield nonce
        finally:
            with self.changed:
                self.waiters.pop(nonce, None)
