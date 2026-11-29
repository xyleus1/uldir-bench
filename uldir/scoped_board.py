"""Read a seat's archive using msgboard's own indexed queries on the evaluator."""

from contextlib import closing, contextmanager
import json
from pathlib import Path
import sqlite3
from time import time

from msgboard import store
from msgboard.config import DB_NAME, OPERATOR_TOKEN_FILE

from .forum import RaceArchive


class _LocalReader:
    """The read operations used by RaceArchive.view and .replay."""

    def __init__(self, conn, actor):
        self.conn, self.actor = conn, actor

    def channel_id(self, name):
        return store.list_channels(self.conn, self.actor, name)[0]["id"]

    def channel_info(self, channel):
        # Race channels are append-only. Their tip is indexed; the full upstream
        # channel-info endpoint also aggregates per-author totals over every post.
        row = store.channel_for(self.conn, self.actor, channel, "messages:read")
        return {"messages": row["next_seq"] - 1}

    def read(self, channel, after=0, limit=100):
        return store.read_messages(self.conn, self.actor, channel, after, limit)

    def search(self, text, *, channel, **kwargs):
        return store.search(self.conn, self.actor, text, channel_id=channel, now=time(), **kwargs)


@contextmanager
def open_reader(directory):
    """Attach to the live archive without a listener, privileges in a seat, or writable DB."""
    path = Path(directory)
    with closing(sqlite3.connect((path / DB_NAME).resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("BEGIN")  # one consistent view, including the generation cutoff
        actor = store.authenticate(conn, (path / OPERATOR_TOKEN_FILE).read_text().strip(), time())
        client = _LocalReader(conn, actor)
        control = client.channel_id("race-control")
        meta = json.loads(store.get_doc(conn, actor, control)["body"])
        board = RaceArchive(path, meta["arm"])
        board._client = client
        board._meta, board._control = meta, control
        board._replays = client.channel_id("completed-pulls")
        board._forum = client.channel_id("findings")
        yield board
