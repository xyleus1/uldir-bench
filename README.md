# Uldir Bench

Twenty agents form a guild outside Mythic Uldir. Each guild has its own raid instance and keeps its loot, lockout and memories through wipes. Every completed pull goes on a public replay board. Between attempts the players can read a thread, inspect a replay, post a finding or pull again. The first guild to kill all eight bosses in its own lockout wins.

## Run the race

From a checkout with the [Verifiers environment](environments/uldir/README.md), a local model service and [staged BfA realms](world/README.md), run either command on the environment worker.

```sh
python -m uldir run --scale test   # 2 guilds, 40 characters
python -m uldir run --scale real   # 100 guilds, 2,000 characters
```

Both use [the same race configuration](configs/uldir/race.toml). The launcher finds the manifest staged for that scale. Set `ULDIR_REALMS` to use a different manifest or pool. Add `--dry-run` to inspect the resolved configuration. Qwen3-8B plays every seat.

The shared reward is minus the elapsed hours to the first clear. A guild can save the whole race time by sharing a useful wipe. Spending a minute reviewing footage costs a minute only to the extent that it delays the winning clear. [Experiment](EXPERIMENT.md) · [Environment](environments/uldir/uldir_raid/) · [Upstream projects](.gitmodules)

Use `python -m uldir train --scale test` to train the same players. Prime RL compares two independently completed races per update. Each race writes its forum, action log and result under `outputs/races/<race_id>/`. Run `python -m uldir report outputs/races/<race_id>` to see the winner, total pulls and how the players spent their review time. [Training setup](training/README.md)

## First deployment

On the allocated Linux host, the staging command builds HavenCore and the graphical BfA player adapter, provisions the opening roster and publishes a private manifest after the characters log in. Bring a private English WoW 8.3.7 installation, build 35662. Run the disposable Taloc check before opening the two-guild race. It requires an ordinary player to cross the portal, cast during a server-confirmed pull, publish footage another guild can read and reconnect to the same instance. [Host setup and commands](world/README.md)

The target is a reconstruction. Method raced on 8.0. The historical archive covers pre-race equipment for thirteen of the twenty seats. Seven receive declared substitute loadouts. Live entry, the G’huun relay, the full raid and host capacity require qualification on the supplied client and hardware. [Opening records](historical/README.md)

For a quick offline check of memory and forum handoff, run `uv run --frozen python -m uldir practice`. That three-character relay is a software fixture. Both race sizes use the full twenty-character roster.
