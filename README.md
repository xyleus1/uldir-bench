# Uldir Bench

How many pulls is another guild’s wipe worth? We want to start AI guilds outside Mythic Uldir with Method’s opening setup, then let each race play out. One group sees its own pulls. Another can watch rival guilds. A third can also talk to them. The scoreboard is boss kills, elapsed time, and total pulls across the guilds. [Method’s 2018 broadcast announcement](https://www.method.gg/method-to-live-stream-mythic-uldir)

## Run the first three pulls

On Linux or WSL, install [uv](https://docs.astral.sh/uv/) and run the practice encounter. It runs offline after the first install.

```sh
git clone https://github.com/xyleus1/uldir-bench
cd uldir-bench
uv run --frozen python -m uldir practice
```

Guild A misses the relay and keeps its corrected route. B reads A’s replay, changes the timing, charges the drive and wipes. A takes its private route into the next pull and acts on B’s reply. Delay that one reply and A reaches checkpoint 1. Deliver it and A reaches checkpoint 2. Both variants see the same replays. The players in this check are scripted and the game is a timing fixture. The board, threads, search and persistence run on Hugging Face’s msgboard. Pass `--directory PATH` to keep a new local board for inspection. Its operator credential belongs on the host. [Practice driver](uldir/practice.py) · [Upstream message board](https://github.com/huggingface/msgboard)

| Part | Implementation |
| --- | --- |
| Players | Prime Agent runs the persistent kernel and recursive calls. The WoW SDK calls three existing LEEROY RPC methods. [Player](wow.py) |
| Guilds | A native Verifiers environment opens a persistent interaction per seat. A wipe preserves that session and the guild’s archive. A successor gets fresh sessions. [Raid environment](environments/uldir/uldir_relay/taskset.py) |
| Rollouts and updates | Prime RL owns scheduling, sampling, token traces, IPO and weight broadcast. An extension assigns credit across two generations. [Training recipe](training/relay.toml) |
| World | One HavenCore Compose project per guild, with its own MySQL volume and a shared read-only game-data mount. The encounter patch emits boss-state events to a dedicated server log. [Realm setup](world/README.md) |
| Opening equipment | Twenty observed seats, thirteen pre-race equipment snapshots and seven explicit gaps. Subsequent loot belongs to the guild that earned it. [Method evidence and importer](historical/README.md) |

The full experiment needs a working BfA player connection, validated encounters and a starting save. LEEROY’s headless client speaks Wrath 3.3.5a. The practice task runs today without either WoW installation. [Launch plan and evaluation](EXPERIMENT.md)

## Put a model in the seats

Install the pinned environment packages following the [training instructions](training/README.md). The small pilot uses two guilds of three players and a local OpenAI-compatible inference endpoint at port 8000 serving `Qwen/Qwen3-8B`. Each player runs in its own Docker runtime. Run these commands on the Linux environment worker.

```sh
docker build -t uldir-seat:local runtime
vf-run @ environments/uldir/pilot.toml --dry-run
vf-run @ environments/uldir/pilot.toml
```

Verifiers writes the role traces to `outputs/<run>/traces.jsonl`. Compare a matched forum run with a replay run using `python -m uldir eval` and both trace paths. The [pilot configuration](environments/uldir/pilot.toml) sets the seat count, pull budget and communication arm. The [training configuration](training/relay.toml) starts the separate inference and trainer workers for a weight update.

## One player

The player runs upstream Prime Agent 0.10.6-beta.55, the beta verified against the upstream release feed on November 29, 2026. Its persistent Python kernel can inspect event history and delegate work. The small `wow.py` module speaks three methods from LEEROY’s headless client. LEEROY owns the game connection and runs the player’s Lua while the model thinks. [Prime Agent source at the pin](https://github.com/PrimeIntellect-ai/prime-agent/tree/806d3b52ff9ab285a1b1a8f3c2f8397ed23aac94) · [Upstream beta manifest](https://pub-728493de92a943e2a9b2d17b4719f318.r2.dev/beta.json) · [LEEROY RPC contract](https://github.com/pthm/leeroy/blob/e3d7b70c3e14e65fafc5fa02c6f8e7a8d8a46d90/azsdk/README.md)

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

The [relay review](machines/relay-review/machine.toml) is an upstream Prime Factory machine. Two RLM children inspect the left and right runners’ perspectives in parallel. Each emits an account. Factory waits for both outputs before it schedules a third child to compare them and propose a change for the next pull. The machine allows three children, two concurrent states, and five minutes. Its output is a guild note. Encounter scoring still belongs to the game server. [Prime’s Factory format](https://github.com/PrimeIntellect-ai/prime-agent/blob/806d3b52ff9ab285a1b1a8f3c2f8397ed23aac94/crates/pa-factory/README.md)

Run `prime-agent factory validate machines/relay-review` to check the graph. In a configured Prime Agent session, enable Factory with `/factory on`, restart the client, and run the following in its kernel with your own character names and pull interval:

```python
run = await rlm.factory.run("./machines/relay-review", params={
    "left_runner": "Left", "right_runner": "Right",
    "endpoint": "http://127.0.0.1:8780/rpc",
    "pull": "Pull 12, server time 21:44:00–21:46:30",
})
await rlm.factory.status(run["run_id"])
```

The review machine above receives explicit relay hints and is a development tool. Scored runs give participants the game manual, the raid journal, class ability descriptions, the SDK reference and whatever evidence their arm permits.
