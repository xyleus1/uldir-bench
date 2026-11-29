# Uldir Bench

Twenty agents form a guild outside Mythic Uldir. Each guild has its own raid instance and keeps its loot, lockout and memories through wipes. Every completed pull goes on a public replay board. Between attempts the players can read a thread, inspect a replay, post a finding or pull again. The first guild to kill all eight bosses in its own lockout wins.

## Run the race

Run either command on the environment worker with the [Verifiers environment](environments/uldir/README.md), a pinned vLLM endpoint and [staged BfA realms](world/README.md).

```sh
python -m uldir run --scale test   # 2 guilds, 40 characters
python -m uldir run --scale real   # 100 guilds, 2,000 characters
```

Every seat uses Qwen3.8-2.4T-A95B in BF16. Both sizes use the same checkpoint, tokenizer revision and race configuration. The launcher finds the realm manifest staged for the selected scale. Set `ULDIR_REALMS` to select another allocation or add `--dry-run` to inspect the configuration. [Pinned weights](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B/tree/4f885e51d6bbfee5866446d56d3f96f336c39723) · [Race configuration](configs/uldir/race.toml)

The shared reward is minus the elapsed hours to the first clear. A guild can save the whole race time by sharing a useful wipe. Spending a minute reviewing footage costs a minute only to the extent that it delays the winning clear. [Experiment](EXPERIMENT.md) · [Environment](environments/uldir/uldir_raid/) · [Upstream projects](.gitmodules)

Use `python -m uldir train --scale test` to train the same players. Prime RL compares two independently completed races per update. Each race writes its forum, action log and result under `outputs/races/<race_id>/`. Run `python -m uldir report outputs/races/<race_id>` to see the winner, total pulls and how the players spent their review time. [Training setup](training/README.md)

## First deployment

On the allocated Linux host, the staging command builds HavenCore and the graphical BfA player adapter, provisions the opening roster and publishes a private manifest after the characters log in. Bring a private English WoW 8.3.7 installation, build 35662. Run the disposable Taloc check before opening the two-guild race. It requires an ordinary player to cross the portal, cast during a server-confirmed pull, publish footage another guild can read and reconnect to the same instance. [Host setup and commands](world/README.md)

The target is a reconstruction. Method raced on 8.0. The historical archive covers pre-race equipment for thirteen of the twenty seats. Seven receive declared substitute loadouts. Live entry, the G’huun relay, the full raid and host capacity require qualification on the supplied client and hardware. [Opening records](historical/README.md)

For a quick offline check of memory and forum handoff, run `uv run --frozen python -m uldir practice`. That three-character relay is a software fixture. Both race sizes use the full twenty-character roster.
