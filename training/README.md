# Train the Uldir policy

Every player samples from the same BF16 Qwen3.8-2.4T-A95B checkpoint, at revision `4f885e51d6bbfee5866446d56d3f96f336c39723`. A rollout starts at the raid entrance and ends when a guild clears all eight bosses in its own lockout. Prime compares two fresh races for each update. Each guild has twenty players. At test scale two guilds per race produce 80 seat traces per update. At real scale one hundred guilds per race produce 4,000. [Pinned model](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B/tree/4f885e51d6bbfee5866446d56d3f96f336c39723) · [World staging](../world/README.md)

## Allocate and stage

This proposed Slurm layout has eight 8-GPU trainer nodes and eight 8-GPU rollout nodes with H200-class memory or better, fast interconnect and a shared POSIX filesystem. Both fleet sizes use the same model. Each trainer node runs eight FSDP workers with expert parallelism of eight. The rollout replica uses TP8 within each node and DP8 with expert parallelism across nodes. That places the 512 experts over 64 GPUs. The size of the active expert set per token is a poor estimate of the memory required to load the whole checkpoint. This layout still needs a full hardware run to establish throughput and peak memory. [Prime multinode launcher](https://github.com/PrimeIntellect-ai/prime-rl/blob/v0.11.0/src/prime_rl/templates/multi_node_rl.sbatch.j2) · [vLLM deployment reference](https://recipes.vllm.ai/Qwen/Qwen3.8-2.4T-A95B)

On a shared Linux checkout with Slurm, uv and the worker's Docker image available, register the race algorithm on the pinned Prime release. Apply the registration patch once on a clean pinned submodule checkout.

```sh
bench="$(pwd)"
prime="$bench/upstream/prime-rl"
git -c url.https://github.com/.insteadOf=git@github.com: submodule update --init --recursive upstream/prime-rl upstream/msgboard
git -C "$prime" apply --check "$bench/training/prime-rl-v0.11.0.patch"
git -C "$prime" apply "$bench/training/prime-rl-v0.11.0.patch"
(cd "$prime" && uv sync --frozen --extra gpu)
uv pip install --python "$prime/.venv/bin/python" --no-deps -e . -e environments/uldir -e upstream/msgboard
docker build -t uldir-seat:local runtime
. "$prime/.venv/bin/activate"
python -m uldir train --scale test --dry-run
```

The dry run renders Prime's trainer, orchestrator, inference, environment-worker and Slurm configs. Stage the model once on a CPU host before booking the GPUs. Use a dedicated HF cache. Prime's trainer calls Hugging Face by model name, so every worker runs offline with that cache's `refs/main` pinned. vLLM also receives explicit model and tokenizer revisions. The preparer checks filenames, byte lengths and Hub blob IDs against the pinned tree, then runs Prime's own Qwen weight conversion on CPU. The source occupies 4.89 TB. Allow another 4.9 TB for conversion and 14.7 TB free on the training volume for two retained full DCP checkpoints and an in-flight save. Staging and checkpoint writes need high sequential I/O throughput. The converted weights and environment packages must be readable at identical paths on each node. Preparation hashes all checkpoint and tokenizer files against their Hub blob IDs before conversion. Mount the prepared HF snapshot and converted weights read-only for the run.

```sh
export HF_HUB_CACHE=/shared/uldir/hf-hub
export ULDIR_TRAIN_STORAGE=/shared/uldir/train
python -m training.cluster prepare
export HF_HUB_OFFLINE=1
export ULDIR_RL_WORKER_ADDRESS=tcp://game-host.internal:7251
# Optional on a cluster with distinct GPU partitions
export ULDIR_SLURM_PARTITION=h200
python -m uldir train --scale test
```

The submitter prints the resolved configuration directory for this attempt. Prime waits for one external environment pool there. On the WoW host, install the same pinned packages, build the seat image and run the following, replacing the directory with the one just printed. The worker uses the scale from the submitted config.

```sh
export HF_HUB_CACHE=/shared/uldir/hf-hub
export ULDIR_REALMS=/local/uldir/fresh-races
export ULDIR_MANUALS="$ULDIR_PRIVATE/manuals"
python -m training.worker "/shared/uldir/train/runs/$run_name/configs/attempt_1/resolved"
```

The game host owns the loopback player connections, local server journals and Docker seat processes. Put one `realms.json` per fresh allocation into the manifest directory under a unique filename. Leave the journals and player RPCs on this host. Use `stage --scale test --realms-only` with distinct `ULDIR_ALLOCATION` values to create those allocations. The absolute journal paths in the copied manifests must keep pointing to the live realms. Each rollout consumes one fresh race. The default eight updates require at least sixteen allocations and replacements for discarded comparisons. At real scale each race still needs one game host capable of supporting its 2,000 clients. The model cluster's additional GPUs do not spread these clients across machines.

The native Slurm pre-run hook restores the local environment plugins after Prime syncs its venv. It checks every node's model snapshot, converted shards, assigned GPUs and free GPU memory, then writes the actual private router and backend addresses into the attempt directory. The game host must resolve and reach those nodes. Prime's orchestrator and trainer must be able to reach its broker and worker payload ports on the private network. Leave the worker running until Prime exits, then stop it with Ctrl-C. If a job fails, stop its worker, preserve the censored records, stage fresh realms and point the next worker at the **new** resolved attempt directory. The command above starts a fresh optimization run. The generated Prime configurations and DCP checkpoints remain available for explicit upstream resume.

## Objective and evidence

Use `train --time-cap SECONDS` to change the default 7,200-second cap per race. Keep fresh allocations available to replace capped or failed races.

Every seat receives the same encounter reward updates. Only an audited 8/8 clear yields a return for training. The two-race algorithm requires both complete rosters, distinct races and the same verified checkpoint and adapter. A tied or rejected pair yields no effective traces. For an accepted pair, each race's advantage is half its return minus half its peer's return. That advantage applies to eligible sampled tokens from the race. The Qwen3.8 renderer preserves those token IDs inside the 16,384-token context. The raid environment masks decisions that missed their action window. Prime's IPO token loss updates the rank-32 LoRA adapter with AdamW at `1e-5`. The adapted weights are the output projections in the 23 full-attention blocks. [Reward and baselines](../EXPERIMENT.md#encounter-rewards) · [Race recipe](race.toml)

For the first accepted pair, save both race receipts and Prime's effective-trace annotations. Join each receipt's `traces` values to `trace_id` in `$prime_run/monitors/file/traces/annotations/orchestrator.index.jsonl`. Verify that `info.ship.step` matches for all 80 test-scale traces and that `info.advantage` is positive for the higher return and negative for the lower return. The two clears need different audited rewards. Varying their elapsed wall time alone can produce a tie.

After a step the trainer writes `broadcasts/step_N/adapter_model.safetensors` and `adapter_config.json`. Prime waits for its completion marker, reloads that directory in place on each rollout backend, and labels sampled tokens with the step. The immutable serving-base alias ends in `-base`. Race receipts record the digest and server-issued version spans of the actual adapter. Verify the first update while versions zero and one are available. Prime retains only the two newest broadcast directories. Check that `checkpoints/step_1/trainer/.metadata` exists, the adapter tensor bytes changed, all rollout workers loaded the same digest and the fixed probe action's log probability changed. The probe, a genuine player trace and the optimizer checkpoint are needed before calling the trained policy qualified. Mount the trained adapter on the frozen serving cluster and run the check on the trainer filesystem.

```sh
python -m uldir qualify-policy --prime-run "$prime_run" --step 1 --training-race "$post_update_race"
```

Preserve step one's broadcast before step three prunes it. The live pilot qualifies the policy change on the staged two-guild hardware. The 100-guild run has its own capacity and shipment check with both 2,000-seat rosters.

Race artifacts are under `$ULDIR_RUNS/<race_id>/`, defaulting to `outputs/races`. Read them with `python -m uldir report <race_directory>`. [Offline relay fixture](relay.md)
