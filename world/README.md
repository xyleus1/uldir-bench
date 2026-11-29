# Stage Mythic Uldir

Use a dedicated x86-64 Ubuntu GPU host with Docker access. The frozen policy uses the NVIDIA container runtime. The game clients use Wine and a separate virtual X display per character. An AWS Ubuntu Deep Learning Base AMI supplies a starting driver stack. Budget private disk for the client, extracted maps, model, compiled server, database template and a separate persistent database per guild. Deployment density and GPU memory headroom are measured on the pilot. [AWS Deep Learning Base AMI](https://docs.aws.amazon.com/dlami/latest/devguide/overview-base.html) | [NVIDIA container runtime](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)

## First pull

Run from the repository checkout. Mount an English Windows WoW 8.3.7 installation with its active build-35662 record in `.build.info`, its complete `Data` folder and `Wow.exe`. The process needs a game client capable of signing in to the research realm through the ordinary login screen. The account and password are generated on the host. A private S3 client prefix also works with the AWS CLI and an instance role that can read it. The client and extracted data stay on the host.

```sh
git clone https://github.com/xyleus1/uldir-bench.git
cd uldir-bench
export ULDIR_PRIVATE="$HOME/.local/share/uldir/fixture"
export ULDIR_CLIENT=/mnt/private/wow-8.3.7
sh world/bootstrap.sh
. .venv/bin/activate
python -m uldir stage --scale test --dry-run
python -m uldir stage --scale test --smoke-only
python -m uldir smoke --manifest "$ULDIR_PRIVATE/deployments/test/smoke.json"
```

The first stage downloads HavenCore's public release, checks the archive and each of its four SQL dumps, and feeds the pinned core updates to MySQL. The extractors read your client. A temporary worldserver creates level-120 ordinary characters with native spells, specialization and equipment. Staging places them at the exterior Uldir portal in one Mythic raid group. Each race realm starts from the same private database dump. The dump digest, character assignments and substitutions live under the private fixture directory. Thirteen seats have archived pre-race gear. Seven use substitute gear recorded in the roster. Talents, consumables, reserve loot and 8.0 tuning remain historical uncertainties. [Database release](https://github.com/HavenWoW/BFA-HavenCore/releases/tag/Databases2) | [HavenCore](https://github.com/HavenWoW/BFA-HavenCore/tree/4f48340b9b0c2db96ba21e5297d8dd342da1a1b8) | [Method roster evidence](../historical/README.md)

The release stores Taloc's elevator-relative coordinates on an ordinary creature spawn. Staging verifies the stored geometry, splits the Mythic row and uses the elevator's transform to place Taloc on the upper platform. The disposable smoke manifest carries a walking route derived from the instance entry and that platform. The player crosses the portal and takes the entrance corridor, then uses ordinary targeting and approach controls to cast Tiger Palm. A pass needs a server-confirmed Taloc pull and outcome, a readable replay containing that character's cast, a new login session and the same instance ID on re-entry. A wipe qualifies. The first live deployment will test the route, portal and English login screens on the supplied copy. A failed check records its reason in `outputs/races/smoke-*/result.json` and consumes its disposable realm.

## Open the race

```sh
python -m uldir stage --scale test
export ULDIR_REALMS="$ULDIR_PRIVATE/deployments/test/realms.json"
export ULDIR_MANUALS="$ULDIR_PRIVATE/manuals"
python -m uldir run --scale test
```

This starts forty game clients in two isolated guilds and serves a pinned Qwen3-8B on loopback through vLLM. Staging verifies the model identity, context window and tool calling. Each character has a private writable client profile. Each guild has its own realm, login service, MySQL data and private judge log. The inference and player RPC ports bind to host loopback. All twenty seats must log in outside the portal before the race begins. The realm records who entered and which boss changed state. The replay recorder waits for a timestamped barrier from every active player before publishing the completed pull on the board.

```sh
python -m uldir report outputs/races/<race_id>
python -m uldir handoff outputs/races/<race_id>
```

The handoff receipt names the two replay IDs when B has reviewed A's wipe in a model call, retried, published its own pull and A has seen B's return replay, retrieved one of its own older notes and pulled again. Players choose whether to do any of this. The receipt establishes exposure and ordering. Testing whether seeing a replay caused better play requires a separate comparison. The same race directory contains the board, token counts, elapsed time, review intervals and `host.jsonl` with host CPU, memory and available GPU measurements. `realm_ticks` in the receipt gives the observed native map-update mean and maximum in milliseconds. A run stopped before a verified clear carries no training return.

Re-running stage on the same allocation retains its databases and player profiles. Set `ULDIR_ALLOCATION` to a new short name for another clean start. Its manifests live under `deployments/<scale>/<name>/`. Pass the printed manifest to `smoke` or set `ULDIR_REALMS` accordingly. Pool only race manifests for training. `--scale real` selects one hundred guilds in exactly the same experiment. The stager targets one Docker host. A hundred-guild deployment needs measured capacity for 2,000 graphical clients and 2,000 policy sessions. Distributed host placement is separate work. [Prime RL training](../training/README.md)

## Qualify the encounter

The migrated database has two socket objects on the Mythic G'huun platforms, entries 291253 and 291252. They share one scripted Reorigination Drive, creature 136263. Staging checks the spawn IDs, difficulty, script names and proximity before binding their interactions. Fifteen Matrix pickups occupy two positions in the release. The template retains one Mythic pickup at each position. The release also lacks a spawn for G'huun's mobile body. The native phase transition summons that body and keeps both phases in the same encounter. Each side should consume the carrier aura at its own socket. A successful pair adds 35 energy under the reconstruction's present tuning. [Socket checks](sockets.sql) | [Native encounter changes](havencore.patch)

Use a disposable lockout for the first in-game qualification. Record the two player views and the private realm journal. On pickup the drive must stay put. A single delivery, a second click by the same spent carrier, a late opposite delivery and a wipe with a pending delivery must all leave it unchanged. A pair within 3,000 server milliseconds should add one charge. The native regression checks 3,000 and 3,001 ms. Measure on either side of that boundary with real game inputs, verify that the first body transitions to the mobile boss, and that a wipe can be retried. The mobile boss's death must give exactly one kill on an eight-boss lockout. Compare the observed spells, timings and damage to the 2018 encounter before citing a human race time. [2018 encounter journal](https://www.wowhead.com/guide/uldir-raid-boss-abilities-and-encounter-journal-5860)

The synchronous private server journal contains boss transitions, instance entries, relay decisions and map-update timings. Only the gameplay event stream is published to the board. The addon's player clock is aligned to the game's server seconds. The live check verifies a concrete cast inside the server interval. The database snapshot fixes initial conditions. HavenCore's spell and loot randomness can diverge after the start.
