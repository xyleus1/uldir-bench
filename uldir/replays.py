"""Indexed player-visible events. The forum carries a short receipt for each completed pull."""

from contextlib import closing
from hashlib import sha256
import json
import sqlite3


def store_clip(directory, events):
    rows = []
    for event in events:
        ms = event.get("elapsed_ms") if isinstance(event, dict) else None
        if type(ms) is not int or not 0 <= ms < 2**63:
            raise ValueError("a replay event needs nonnegative elapsed_ms from pull start")
        body = json.dumps(event, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))
        rows.append((ms, body))
    rows.sort(key=lambda row: row[0])
    digest = sha256()
    for _, body in rows:
        digest.update(body.encode("utf-8") + b"\n")
    clip = digest.hexdigest()
    with closing(sqlite3.connect(directory / "clips.sqlite", timeout=30)) as conn, conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("""CREATE TABLE IF NOT EXISTS events (
            clip TEXT, ordinal INTEGER, ms INTEGER, body TEXT,
            PRIMARY KEY (clip, ordinal)) WITHOUT ROWID""")
        conn.execute("CREATE INDEX IF NOT EXISTS clip_time ON events(clip, ms, ordinal)")
        conn.executemany("INSERT OR IGNORE INTO events VALUES (?,?,?,?)",
                         ((clip, i, ms, body) for i, (ms, body) in enumerate(rows)))
    return {"clip_id": clip, "event_count": len(rows), "last_event_ms": rows[-1][0] if rows else None}


def read_clip(directory, receipt, start_ms, after, limit):
    if (type(start_ms) is not int or not 0 <= start_ms < 2**63
            or type(after) is not int or not -1 <= after < 2**63 - 1
            or type(limit) is not int or not 1 <= limit <= 64):
        raise ValueError("invalid replay timestamp, cursor or page size (1..64)")
    uri = (directory / "clips.sqlite").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as conn:
        clip = receipt["clip_id"]
        rows = conn.execute("""SELECT ordinal,body FROM events WHERE clip=? AND ordinal>=MAX(?,
            (SELECT ordinal FROM events WHERE clip=? AND ms>=? ORDER BY ms,ordinal LIMIT 1))
            ORDER BY ordinal LIMIT ?""", (clip, after + 1, clip, start_ms, limit + 1)).fetchall()
    return {"replay_id": receipt["replay_id"], "guild": receipt["guild"], "start_ms": start_ms,
            "events": [json.loads(body) for _, body in rows[:limit]],
            "next_after": rows[limit-1][0] if len(rows) > limit else None}
