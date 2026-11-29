"""Player tools for a Prime Agent kernel connected to a LEEROY RPC endpoint."""

import json
import math
from urllib.request import Request, urlopen
from uuid import uuid4


class RPCError(RuntimeError):
    """The client daemon rejected the call or returned an invalid response."""

    def __init__(self, message, *, code=None, detail=""):
        super().__init__(message)
        self.code = code
        self.detail = detail


class Player:
    def __init__(self, character: str, endpoint: str = "http://127.0.0.1:8780/rpc"):
        if not character.strip():
            raise ValueError("A character name is required")
        self.character = character
        self.endpoint = endpoint

    def _call(self, method, params, timeout=15):
        request_id = uuid4().hex
        payload = {
            "jsonrpc": "2.0",
            "id": request_id,
            "method": method,
            "params": {"char": self.character, **params},
        }
        request = Request(
            self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(request, timeout=timeout) as response:
            body = json.load(response)
        if not isinstance(body, dict) or body.get("id") != request_id or body.get("jsonrpc") != "2.0":
            raise RPCError(f"{method} received an invalid JSON-RPC response")
        if "error" in body:
            error = body["error"]
            details = error if isinstance(error, dict) else {}
            raise RPCError(f"{method}: {error}", code=details.get("code"), detail=details.get("message", ""))
        if "result" not in body:
            raise RPCError(f"{method} returned no result")
        return body["result"]

    def lua(self, source: str):
        """Evaluate Lua once in the character's existing session."""
        return self._call("script.eval", {"code": source})

    def events(self, *, since: int = 0, types: tuple[str, ...] = (), limit: int = 50):
        """Read a page of player-visible events after a sequence number."""
        return self._call("events.query", {"since": since, "types": types, "limit": limit})

    def wait(self, *, since: int | None = None, types: tuple[str, ...] = (), seconds: float = 60):
        """Wait for a matching event. With no cursor, start at the current event."""
        if not math.isfinite(seconds) or not 0 < seconds <= 600:
            raise ValueError("seconds must be greater than zero and at most 600")
        params = {"types": types, "timeout_s": seconds}
        if since is not None:
            params["since"] = since
        return self._call("events.wait", params, timeout=seconds + 5)
