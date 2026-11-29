"""The evaluator hosts this shared MCP tool. Verifiers signs each seat's state route."""

import asyncio
from typing import Literal

import verifiers.v1 as vf

from uldir.scoped_board import open_reader


class BoardScope(vf.State):
    directory: str = ""
    generation: int = 0
    guild: str = ""


class BoardTools(vf.Toolset[vf.SharedToolsetConfig, BoardScope]):
    TOOL_PREFIX = "board"

    @vf.tool
    async def search(self, feed: Literal["private", "replays", "forum"], query: str = "",
                     before: int | None = None, limit: int = 6) -> dict:
        """Search one visible feed, newest first. Pass next_before to fetch older matches."""
        if not 1 <= limit <= 12 or len(query) > 128:
            raise ValueError("Use 1..12 results and at most 128 search characters.")
        scope = self.state
        if not scope.directory or not scope.guild:
            raise ValueError("No seat is bound to this session.")

        def read():
            with open_reader(scope.directory) as archive:
                rows = archive.view(scope.generation, scope.guild, query=query, before=before, limit=limit, feed=feed)[feed]
                return {"rows": rows, "next_before": rows[-1]["id"] if len(rows) == limit else None}

        return await asyncio.to_thread(read)

    @vf.tool
    async def thread_evidence(self, thread_id: int) -> dict:
        """Count posts, replay citations, and distinct cited replays across a whole visible thread.

        Use a root post's id or a reply's thread_id from search. Different replays can share a cause.
        """
        scope = self.state
        if not scope.directory or not scope.guild:
            raise ValueError("No seat is bound to this session.")

        def read():
            with open_reader(scope.directory) as archive:
                return archive.thread_evidence(scope.generation, scope.guild, thread_id)

        return await asyncio.to_thread(read)

    @vf.tool
    async def replay(self, replay_id: str) -> dict:
        """Read the completed replay cited by a visible finding."""
        scope = self.state
        if not scope.directory or not scope.guild:
            raise ValueError("No seat is bound to this session.")

        def read():
            with open_reader(scope.directory) as archive:
                return archive.replay(scope.generation, scope.guild, replay_id)

        return await asyncio.to_thread(read)


if __name__ == "__main__":
    BoardTools.run()
