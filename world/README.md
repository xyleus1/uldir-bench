# Stage Mythic Uldir

Use an x86-64 Ubuntu game host with Docker. The clients run in Wine with one virtual X display per character. Budget private disk for the client, extracted maps, compiled server, opening database and a persistent database per guild. The disposable Taloc check runs independently of model inference. The frozen policy runs on a separate NVIDIA fleet. [AWS Deep Learning Base AMI](https://docs.aws.amazon.com/dlami/latest/devguide/overview-base.html) | [NVIDIA container runtime](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)

## First pull

Run from the repository checkout. Use a private working copy of the approved English WoW Circle `8.3.7.35662` installation with its active record in `.build.info`, complete CASC `Data` folder and `Wow.exe`. Staging and the player launcher verify executable SHA-256 `dd71efe012c5832e358942a421e4d8721790fab2b4ba82d0085e6a961be761ee`. The client directory mounts read-only with a writable submount for the working `Data` folder. Keep a private snapshot of the source before first launch. Each seat has its own Wine prefix and game settings. A private S3 client prefix also works with the AWS CLI and an instance role that can read it. The client and extracted data stay on the host.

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

The pinned BF16 checkpoint contains 4.89 TB of weights before runtime memory. The vLLM recipe lists six eight-H200 nodes as one inference configuration. The launcher uses tensor parallelism within a host and pipeline parallelism between hosts. Training needs a separate allocation. [Qwen weight index](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B/blob/4f885e51d6bbfee5866446d56d3f96f336c39723/model.safetensors.index.json) | [vLLM H200 recipe](https://recipes.vllm.ai/Qwen/Qwen3.8-2.4T-A95B?hardware=h200) | [Prime training](../training/README.md)

To use an existing private service, export `ULDIR_INFERENCE_URL=http://<head>:8000/v1`. The vLLM server must load this checkout's `uldir.vllm_identity.policy_identity` middleware. If the endpoint needs a bearer token, export `ULDIR_INFERENCE_API_KEY` on the launcher and environment worker. To start vLLM on an allocated cluster, set `ULDIR_INFERENCE_CLUSTER` to a private inventory JSON file. Supply one entry per host in rank order, with rank zero first. For example, one entry in the `nodes` array is `{"context":"gpu01","address":"10.0.1.11","cache":"/mnt/hf"}`. Each context names a working Docker context on the game host. Give every rank an absolute model cache path and access to the pinned weights. Restrict rank traffic to the private cluster network. The launcher discovers GPU counts and configures the commands for each node.

### Prepare the Ohio checkpoint and inference service

On a CPU transfer worker in Ohio, use Python 3.11 or newer, curl, and a recent AWS CLI v2. Point `--s3` at a private encrypted bucket and a dedicated prefix. The instance role needs bucket location and prefix listing, plus object access under the destination. Provide at least 32 GiB of spool space for every worker, plus filesystem headroom. The command resumes interrupted downloads, skips verified uploads, and publishes `manifest.json` at the revision prefix after every file has been checked.

```sh
python3 -m uldir.checkpoint stage --s3 s3://<private-bucket>/uldir/checkpoints \
  --work-dir /mnt/uldir/model-transfer --workers 8
```

A second CPU worker can use the same S3 prefix and its own spool with `--shard-range 107:213`. It processes only those inclusive weight shard numbers, starting at the high end. Keep the full staging command running so it can verify all files and publish the manifest.

Use the emitted revision prefix for an FSx for Lustre data repository association mounted at `/mnt/hf`. Give FSx read access to the S3 data and its encryption key if applicable. Import file metadata before running cache verification from a CPU client. Verification reads and checks every byte, which hydrates the files before GPU startup.

```sh
python3 -m uldir.checkpoint verify-cache --cache /mnt/hf --workers 8
```

Mount the verified cache on every GPU node at the inventory's `cache` path and set `"offline_cache": true` in the inventory. For an EFA cluster, include each node's EFA user-verbs device paths in `"efa_devices"`, for example `["/dev/infiniband/uverbs0"]`. The launcher uses the pinned EFA build of vLLM 0.34.0 for those nodes, runs a GPU collective across the hosts, and checks that NCCL used Libfabric with the EFA provider. Each offline rank checks the cache receipt before model startup. Supply the inventory and run the checks from the game worker on the private network.

```sh
python -m uldir.inference start --receipt outputs/inference-start.json
python -m uldir.inference check --sessions 40 --receipt outputs/inference-load.json
```

```sh
scale=test
python -m uldir stage --scale "$scale"
python -m uldir run --scale "$scale"
```

This starts forty game clients in two guilds. Staging checks the loaded weights and tokenizer revisions, precision, context window, adapter identity and tool calling. Each character has a private writable client profile and a loopback player RPC. Each guild has its own realm, login service, MySQL data and judge log. All twenty seats log in outside the portal before the race begins. The recorder waits for a timestamped barrier from every active player before publishing a completed pull. For a Prime training allocation, use `stage --scale test --realms-only`. Prime starts its own rollout workers.

To stage the CPU-only pilot while inference is still being prepared, use a fresh `ULDIR_ALLOCATION` with `python -m uldir stage --mode test --agents 40 --realms-only`. This stages the two race realms. Before publishing `realms.json`, staging verifies both native journals and checks both guilds' live opening identities concurrently. The manifest records the Circle executable digest and the time of the opening checks. Use a separate disposable allocation for the Taloc smoke.

Qualify the game host in a disposable allocation before staging the actual pilot. Use a unique `capacity-` name. The command walks all 40 ordinary characters into their respective Mythic instances and exercises movement and observations for 30 minutes near the entrance. It records native map ticks, Docker process identity, and CPU, RAM and disk usage. Inspect the `result.json` and the three JSONL files in the requested output directory. The rehearsal consumes this allocation when game input starts.

```sh
export ULDIR_ALLOCATION="capacity-$(date -u +%Y%m%dT%H%M%S)"
python -m uldir stage --mode test --agents 40 --realms-only --capacity-rehearsal
python -m uldir capacity-rehearsal \
  --manifest "$ULDIR_PRIVATE/deployments/test/$ULDIR_ALLOCATION/realms.json" \
  --output-dir "outputs/$ULDIR_ALLOCATION"
```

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
