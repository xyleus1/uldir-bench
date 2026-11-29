# Training on the relay

The task is `uldir-relay`. Two runners choose how long to wait at their respective sockets. One player can respond after the drive charges. The other seats can report observations or propose a test. The referee records an on-time pair and the response as separate checkpoints. This is a deterministic practice encounter. A clear here establishes the training path; the Mythic G'huun server will need its own verifier.

## One training sample

One Verifiers `Episode` is a two-generation history. A guild keeps its own raider interactions across wipes. At the boundary we seal the archive, close the sessions and create fresh ones in the same roles. Each recipient sees the private, replay or forum view its condition allows. All guilds in a pull wave choose from one pre-pull snapshot. A team that clears stops launching pulls. Other teams can finish their own attempts within the budget.

For a server-confirmed success `S` (0 or 1), score `r = 2*S - 1 + beta*S*tau/(tau + elapsed)`. Elapsed time runs from release of that generation through the first verified clear. A failure is worth −1 at any elapsed time. The primary training arm uses `beta=0`. The latency arm uses `beta=0.1` and the same predeclared `tau` in seconds. In practice this clock includes host scheduling and inference. Compare latency on equivalent hardware.

| Credit | Generation 1 decisions | Generation 2 decisions |
| --- | --- | --- |
| Guild | Own guild's first reward / 2 | Own guild's second reward / 2 |
| Race | First generation's race reward / 2 | Second generation's race reward / 2 |
| Lineage | Sum of both race rewards / 2 | Second generation's race reward / 2 |

The race reward uses the earliest clear by any guild. The orchestrator subtracts the mean return of the **other independent histories** for the same task, credit arm and generation. The guild contrast matches the guild identifier across histories. Archive text and observations enter the next prompt as context. The trainer updates sampled model actions and text, including eligible child branches. Prime handles prefix deduplication, per-token staleness and IPO. Missing behavior log probabilities or ambiguous generating steps fail the training record check. [Tagged Prime algorithms](https://github.com/PrimeIntellect-ai/prime-rl/blob/v0.11.0/docs/algorithms.md)

## Run on Linux

Use Prime's `v0.11.0` checkout at `4cec527` and its Verifiers submodule at `16cc409`. The two-file registration patch adds the `uldir` algorithm discriminator and the runtime class to Prime's registry. Prime's release does not discover custom training algorithms by import path. These commands run from the Uldir repository root. All workers need the same packages and source revisions.

```sh
bench="$(pwd)"
prime="$bench/upstream/prime-rl"
git -c url.https://github.com/.insteadOf=git@github.com: submodule update --init --recursive
git -C "$prime" apply --check "$bench/training/prime-rl-v0.11.0.patch"
git -C "$prime" apply "$bench/training/prime-rl-v0.11.0.patch"
cd "$prime"
uv sync --frozen --extra gpu
uv pip install --python .venv/bin/python --no-deps -e "$bench" -e "$bench/upstream/msgboard" -e "$bench/environments/uldir"
uv run --no-sync python -m unittest discover -s "$bench/tests" -p 'test_training*.py' -v
```

For a CPU-only integration checkout use the same source pins and install the CPU PyTorch and Triton packages for the trainer test, plus Verifiers and the project dependencies. The native evaluation test runs Verifiers' null harness against a scripted local HTTP endpoint and exercises both generations. A separate test passes typed Verifiers nodes through the registered algorithm, Prime's sample compiler, stale-token mask and IPO gradient on CPU. No downloaded model is required for these tests.

The GPU recipe assumes one trainer GPU, one inference GPU and a shared checkpoint directory. Each Docker seat must have the ordinary `raider` user, the pinned Prime Agent beta at `/opt/uldir/prime/prime-agent`, and its matching kernel at `/opt/uldir/kernel/bin/python`. Tag this image `uldir-seat:local` on each environment worker. The upstream ACP harness starts a process per session. Our adapter preserves the full Hugging Face model name on Prime's trace-scoped chat-completions transport. The runtime uses framework-only egress. [Verifiers ACP sessions](https://github.com/PrimeIntellect-ai/verifiers/blob/16cc409ec6c6512da99238598666f83daed20c2c/verifiers/v1/acp/__init__.py#L114-L141)

```sh
uv run --no-sync rl @ "$bench/training/relay.toml"
```

The recipe specifies Qwen3-8B, rank-32 LoRA and eight independent histories per optimizer group. Change `orchestrator.train.algo.credit` to run the three credit arms, `env.arm` to select visibility, and `env.beta` for the latency ablation. Report clear probability and total pulls alongside the shaped reward. The hardware qualification run must demonstrate a changed adapter, unchanged base parameters, a changed served distribution at the new version, and retained generation-1 action tokens.

## Race records

Read `episode.traces[0].info["uldir"]["receipt"]["rows"]` once per episode. The two rows include generation, visibility, model, scenario, history ID, matched seed, replicate, total started pulls, first-clear pull and elapsed seconds. A simultaneous wave counts every pull already launched when its first guild clears. The overall pull budget is guild count × per-guild limit; the `guilds` map records individual pull depths.

For paired frozen-model evaluation set `env.taskset.paired_eval=true`, enumerate the desired `env.taskset.replicates_per_seed`, and request **one rollout per enumerated task** per visibility arm. These are matched starting fixtures. A true fork of the same donor archive needs a shared donor snapshot. Training gives independently sampled copies of the same task different history IDs. Multiple rows from one recipient or one history are dependent observations.
