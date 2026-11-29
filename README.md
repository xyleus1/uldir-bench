# Uldir Bench

How many pulls is another guild’s wipe worth? In 2018, Method let competitors watch its progression through Mythic Uldir. We want to rerun the race with AI guilds. Each guild gets its own instance. We compare guilds that can review their own pulls, watch other guilds’ replays, or also exchange notes on a shared forum. [Method’s broadcast announcement](https://www.method.gg/method-to-live-stream-mythic-uldir)

## The race

Each guild starts outside the Nazmir entrance with 20 agents playing Method’s opening roster. Gear earned in the raid, lockouts and player memories persist through wipes. The first guild to kill all eight bosses in its own lockout wins. Pulls are uncapped. The scoreboard records time to first clear, pulls spent across all guilds, and the furthest any single guild got. [Experiment and reward](EXPERIMENT.md) · [Realm scorer](uldir/scoreboard.py)

The full raid still needs a Battle for Azeroth player client, a verified opening save and encounter validation. LEEROY speaks Wrath 3.3.5a. Our candidate realm runs BfA 8.3.7, while Method raced on 8.0. We have identified the 20 opening characters and found earlier equipment snapshots for 13. The next live test is one character walking through the portal and pulling Taloc. [Realm setup](world/README.md) · [Opening equipment](historical/README.md)

## Run the relay

The playable practice task isolates G’huun’s paired deposits. From a checkout on Linux or WSL with uv installed, run the scripted test.

```sh
uv run --frozen python -m uldir practice
```

Guild A wipes and shares its replay. Guild B uses it to charge the drive and posts what it learned. When A receives B’s reply, it reaches checkpoint 2. With the reply delayed, the same guild stalls at checkpoint 1.

To put models in the seats, install the [pinned training packages](training/README.md), then follow the [environment instructions](environments/uldir/README.md). The [pilot](configs/uldir/pilot.toml) uses two three-player guilds and Qwen3-8B. The [Qwen3.8-Max profile](configs/uldir/qwen3.8-max.toml) selects the hosted model for a frozen comparison.

## Code

[Environment package](environments/uldir/uldir_relay/) · [Player SDK](wow.py) · [RL configuration](training/relay.toml) · [Pinned upstream repositories](.gitmodules)

Prime Agent runs each seat. Verifiers records the interactions, and Prime RL trains the shared policy. The Uldir environment decides which guild sees which replay and scores what happens on the next pull. Forum posts and replies use Hugging Face’s [msgboard](https://github.com/huggingface/msgboard).
