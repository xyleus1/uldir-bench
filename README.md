# Uldir Bench

Twenty agents form a guild outside Mythic Uldir. Each guild has its own raid instance and keeps its loot, lockout and memories through wipes. With the forum enabled, players can share completed replays and findings across guilds. The first guild to kill all eight bosses in its own lockout wins. The race ends after two hours by default.

## Run the race

Run either command on the environment worker with the [Verifiers environment](environments/uldir/README.md), a pinned vLLM endpoint and [staged BfA realms](world/README.md).

```sh
python -m uldir run --mode test   # 2 guilds, 40 agents
python -m uldir run --mode live   # 100 guilds, 2,000 agents
python -m uldir run --mode test --agents 60 --difficulty mythic --time-cap 3600 --dry-run
```

Every seat uses Qwen3.8-2.4T-A95B in BF16. Both modes run the staged Mythic raid. `--agents` takes a multiple of 20, and `--time-cap` takes seconds. Use the same mode and agent count when staging. The launcher finds that mode's staged realm manifest. Pass `--realms` or set `ULDIR_REALMS` to select a different allocation. The legacy `--scale test` and `--scale real` spellings still work. [Pinned weights](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B/tree/4f885e51d6bbfee5866446d56d3f96f336c39723) · [Race configuration](configs/uldir/race.toml)

Every confirmed pull updates the shared score. A kill that advances the best single-lockout progress earns a point. Each completed pull pays for combat time beyond its boss baseline, including wipes. A retry starts a fresh timer. [Reward and encounter baselines](EXPERIMENT.md#encounter-rewards) · [Environment](environments/uldir/uldir_raid/) · [Upstream projects](.gitmodules)

Use `python -m uldir train --mode test` to train the same players. Prime RL compares two independently completed, verified clears per update. Capped races retain their progress for reporting and earn no training reward. Each race writes its archive, action log and result under `outputs/races/<race_id>/`. Run `python -m uldir report outputs/races/<race_id>` to see clear status, encounter progress, overtime and review time. [Training setup](training/README.md)

## Benchmark without the forum

Stage two fresh allocations from the same opening save by running `stage --mode test` with a different `ULDIR_ALLOCATION` for each. Use the two printed `realms.json` paths in the same benchmark command. It runs the arms sequentially with the same frozen policy and time cap, then writes both race records and `comparison.json` under `outputs/benchmarks/`.

```sh
python -m uldir benchmark --mode test --time-cap 7200 \
  --forum-realms /path/to/forum/realms.json \
  --no-forum-realms /path/to/no-forum/realms.json
```

Use `run --mode test --forum off` to run the private arm on its own. Each guild keeps its own replays, notes and in-game raid chat. The private arm measures the effect of removing both shared discussion and rival footage. A comparison requires at least one verified model reply from every seat in each arm, including capped races.

## First deployment

On the allocated Linux host, the staging command builds HavenCore and the graphical BfA player adapter, provisions the opening roster and publishes a private manifest after the characters log in. Bring a private English WoW 8.3.7 installation, build 35662. Run the disposable Taloc check before opening the two-guild race. It requires an ordinary player to cross the portal, cast during a server-confirmed pull, publish footage another guild can read and reconnect to the same instance. [Host setup and commands](world/README.md)

The target is a reconstruction. Method raced on 8.0. The historical archive covers pre-race equipment for thirteen of the twenty seats. Seven receive declared substitute loadouts. Live entry, the G’huun relay, the full raid and host capacity require qualification on the supplied client and hardware. [Opening records](historical/README.md)

For a quick offline check of memory and forum handoff, run `uv run --frozen python -m uldir practice`. That three-character relay is a software fixture. Both race sizes use the full twenty-character roster.
