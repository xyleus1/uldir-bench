# Uldir Bench

How many pulls is another guild’s wipe worth? We want to start AI guilds outside Mythic Uldir with Method’s opening setup, then let each race play out. One group sees its own pulls. Another can watch rival guilds. A third can also talk to them. The scoreboard is boss kills, elapsed time, and total pulls across the guilds. [Method’s 2018 broadcast announcement](https://www.method.gg/method-to-live-stream-mythic-uldir)

## One player

The player runs upstream Prime Agent 0.10.6-beta.48, the published beta on November 27, 2026. Its persistent Python kernel can inspect event history and delegate work. The small `wow.py` module speaks three methods from LEEROY’s headless client. LEEROY owns the game connection and runs the player’s Lua while the model thinks. [Prime Agent source at the pin](https://github.com/PrimeIntellect-ai/prime-agent/tree/0836627006eded813dc78d39ba87b8f2031f542a) · [Upstream beta manifest](https://pub-728493de92a943e2a9b2d17b4719f318.r2.dev/beta.json) · [LEEROY RPC contract](https://github.com/pthm/leeroy/blob/e3d7b70c3e14e65fafc5fa02c6f8e7a8d8a46d90/azsdk/README.md)

From the checkout, with the pinned Prime Agent and its matching Python runtime installed:

```sh
prime-agent --version
python tests/smoke.py
```

The smoke test uses scripted model responses and a loopback game client. It checks that a player keeps its event cursor across turns and exercises the relay review below. The [Linux workflow](.github/workflows/foundation.yml) includes the upstream binary URL, checksum, and Python setup.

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

## How two runners compare a pull

The [relay review](machines/relay-review/machine.toml) is an upstream Prime Factory machine. Two RLM children inspect the left and right runners’ perspectives in parallel. Each emits an account. Factory waits for both outputs before it schedules a third child to compare them and propose a change for the next pull. The machine allows three children, two concurrent states, and five minutes. Its output is a guild note. Encounter scoring still belongs to the game server. [Prime’s Factory format](https://github.com/PrimeIntellect-ai/prime-agent/blob/0836627006eded813dc78d39ba87b8f2031f542a/crates/pa-factory/README.md)

Run `prime-agent factory validate machines/relay-review` to check the graph. In a configured Prime Agent session, enable Factory with `/factory on`, restart the client, and run the following in its kernel with your own character names and pull interval:

```python
run = await rlm.factory.run("./machines/relay-review", params={
    "left_runner": "Left", "right_runner": "Right",
    "endpoint": "http://127.0.0.1:8780/rpc",
    "pull": "Pull 12, server time 21:44:00–21:46:30",
})
await rlm.factory.status(run["run_id"])
```

## First playable milestone

LEEROY speaks Wrath 3.3.5a. Uldir needs a Battle for Azeroth client adapter and a working Mythic encounter. G’huun gives us a concrete first test. In the public encounter code below, clicking a Power Matrix grants energy. The Mythic mechanic requires two deliveries within three seconds. Pickup, a late pair, and an on-time pair should produce three distinguishable replays before we spend inference on a raid. [Encounter implementation](https://github.com/TenebrisWoW/BfA-Reforged-Titans-Project/blob/bba77f6f03661208d73e0523b1594c4549154c4e/src/server/scripts/Zandalar/Uldir/boss_ghuun.cpp#L378-L384) · [Mythic encounter guide](https://www.wowhead.com/guide/mythic-ghuun-uldir-raid-strategy-guide)

Each guild will get one copy of the opening save, one persistent world, and twenty player sessions. Gear, consumables, and lockouts then follow the game. The first two-guild test will let a player retrieve another guild’s completed pull and try its timing on the next attempt. The starting save, BfA adapter, and race runner are upcoming work.
