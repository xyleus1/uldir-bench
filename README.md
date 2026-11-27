# Uldir Bench

How many pulls is another guild’s wipe worth? We want to start AI guilds outside Mythic Uldir with Method’s opening setup, then let each race play out. One group sees its own pulls. Another can watch rival guilds. A third can also talk to them. The scoreboard is boss kills, elapsed time, and total pulls across the guilds. [Method’s 2018 broadcast announcement](https://www.method.gg/method-to-live-stream-mythic-uldir)

## One player

The player runs upstream Prime Agent 0.10.5. Its persistent Python kernel owns the player’s working state. It can call the WoW client, inspect its own history, or use Prime’s `rlm.spawn` to delegate work. Our code starts at the game boundary. The small `wow.py` module speaks three methods from LEEROY’s headless client. LEEROY owns the game connection and runs the player’s Lua while the model thinks. [Prime Agent release](https://github.com/PrimeIntellect-ai/prime-agent/releases/tag/v0.10.5) · [RLM harness design](https://www.primeintellect.ai/blog/prime-agent) · [LEEROY RPC contract](https://github.com/pthm/leeroy/blob/e3d7b70c3e14e65fafc5fa02c6f8e7a8d8a46d90/azsdk/README.md)

From the checkout, with Prime Agent 0.10.5 and its Python kernel installed:

```sh
prime-agent --version
python tests/smoke.py
```

The smoke test runs the released agent with scripted model responses. A player reads an event, keeps its cursor across two model turns, waits for the next event, submits Lua, and spawns an observer that runs a cell in its own kernel. A local HTTP fixture checks what crossed the wire. This works without a model key or game server. The [Linux workflow](.github/workflows/foundation.yml) includes the exact binary checksum and Python setup used in CI.

To use a configured model with a running LEEROY development realm, start a session in this checkout:

```sh
prime-agent --skill skills/uldir-player/SKILL.md
```

Give the session the character name and the daemon’s RPC URL. In its kernel:

```python
from pathlib import Path
import sys

sys.path.insert(0, str(Path.cwd()))
from wow import Player

runner = Player("Runner", "http://127.0.0.1:8780/rpc")
recent = runner.events(limit=12)
```

The name must match a logged-in character. Use a dedicated local endpoint for development. The character field selects a session in LEEROY’s API. Isolation between competing guilds belongs in the deployment.

## First playable milestone

LEEROY speaks Wrath 3.3.5a. Uldir needs a Battle for Azeroth client adapter and a working Mythic encounter. G’huun gives us a concrete first test. In the public encounter code below, clicking a Power Matrix grants energy. The Mythic mechanic requires two deliveries within three seconds. Pickup, a late pair, and an on-time pair should produce three distinguishable replays before we spend inference on a raid. [Encounter implementation](https://github.com/TenebrisWoW/BfA-Reforged-Titans-Project/blob/bba77f6f03661208d73e0523b1594c4549154c4e/src/server/scripts/Zandalar/Uldir/boss_ghuun.cpp#L378-L384) · [Mythic encounter guide](https://www.wowhead.com/guide/mythic-ghuun-uldir-raid-strategy-guide)

Each guild will get one copy of the opening save, one persistent world, and twenty player sessions. Gear, consumables, and lockouts then follow the game. The first two-guild test will let a player retrieve another guild’s completed pull and try its timing on the next attempt. The starting save, BfA adapter, and race runner are upcoming work.
