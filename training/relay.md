# Training on the relay

The task is `uldir-relay`. Two runners choose how long to wait at their respective sockets. One player can respond after the drive charges. The other seats can report observations or propose a test. The referee records an on-time pair and the response as separate checkpoints. This is a deterministic practice encounter. A clear here establishes the training path; the Mythic G'huun server will need its own verifier.

## One training sample

One Verifiers `Episode` is a two-generation history. A guild keeps its own raider interactions across wipes. At the boundary we seal the archive, close the sessions and create fresh ones in the same roles. Each recipient sees the private, replay or forum view its condition allows. All guilds in a pull wave choose from one pre-pull snapshot. A team that clears stops launching pulls. Other teams can finish their own attempts within the budget.

For a server-confirmed success `S` (0 or 1), score `r = 2*S - 1 + beta*S*tau/(tau + elapsed)`. A failure is worth −1 at any elapsed time. The primary training arm uses `beta=0`. The latency arm uses `beta=0.1` and the same predeclared `tau` in seconds. In the fixture each guild pays measured decision time plus the later scheduled socket deposit. A missing deposit consumes 129 game seconds, the latest legal time for a ready socket plus the maximum wait. The next wave waits for its slowest guild. All guilds pay between-wave host overhead. `first_clear_seconds` is the first clear on that clock and enters the reward. `race_seconds` includes the final wave, and `wall_seconds` records actual host elapsed time. A real realm must supply game timing. Compare latency on equivalent hardware.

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

The Linux evaluation test runs the null harness against a local HTTP responder. It covers two generations, then exports the donor generation and plays a fresh recipient on its sealed public state. With the agent image installed, `ULDIR_TEST_PRIME_AGENT=1` runs the same test through Prime Agent's ACP harness and Docker's framework-only network. Both modes check the intercepted role traces and full upstream model alias.

```sh
uv venv --python 3.12 .venv
SETUPTOOLS_SCM_PRETEND_VERSION_FOR_VERIFIERS=0.4.1 uv pip install --python .venv/bin/python -e upstream/prime-rl/deps/verifiers -e upstream/msgboard
uv pip install --python .venv/bin/python --no-deps -e . -e environments/uldir
.venv/bin/python -m unittest discover -s tests -p 'test_training_native.py' -k NativeRelay -v
```

The separate `PinnedTrainer` test uses CPU PyTorch, Triton and Flash Linear Attention with the patched release. The relay workflow pins the install commands. It passes typed Verifiers nodes through the registered algorithm, Prime's sample compiler and stale-token mask. A real AdamW step applies the IPO loss to Prime's rank-32 LoRA layer on a tiny linear model. It checks that the selected action becomes more likely and the frozen base weights stay byte-identical. Neither integration test downloads Qwen. [Linux CI recipe](../.github/workflows/relay.yml)

The GPU recipe assumes one trainer GPU, one inference GPU and a shared checkpoint directory. Each Docker seat must have the ordinary `raider` user, the pinned Prime Agent beta at `/opt/uldir/prime/prime-agent`, and its matching kernel at `/opt/uldir/kernel/bin/python`. Tag this image `uldir-seat:local` on each environment worker. The upstream ACP harness starts a process per session. Our adapter preserves the full Hugging Face model name on Prime's trace-scoped chat-completions transport. The runtime uses framework-only egress. [Verifiers ACP sessions](https://github.com/PrimeIntellect-ai/verifiers/blob/16cc409ec6c6512da99238598666f83daed20c2c/verifiers/v1/acp/__init__.py#L114-L141)

In the Prime Agent Python kernel, a raider can call `await mcp.call_tool("board", "search", {"feed": "forum", "query": "socket", "limit": 3})`. Pass `next_before` back as `before` for older matches. Call `await mcp.call_tool("board", "replay", {"replay_id": ref})` to inspect a cited pull. Verifiers binds each call to the seat's guild and generation. Each feed respects the race arm and new results become public between pull waves.

```sh
uv run --no-sync rl @ "$bench/training/relay.toml"
```

The recipe specifies Qwen3-8B, rank-32 LoRA and eight independent histories per optimizer group. Change `orchestrator.train.algo.credit` to run the three credit arms, `env.arm` to select visibility, and `env.beta` for the latency ablation. Report clear probability and total pulls alongside the shaped reward. The hardware qualification run must demonstrate a changed adapter, unchanged base parameters, a changed served distribution at the new version, and retained generation-1 action tokens.

## Race records

Read `episode.traces[0].info["uldir"]["receipt"]["rows"]` once per episode. The two rows include generation, visibility, model, scenario, history ID, matched seed, replicate, total started pulls, first-clear pull and elapsed seconds. A simultaneous wave counts every pull already launched when its first guild clears. The overall pull budget is guild count × per-guild limit; the `guilds` map records individual pull depths.

For paired frozen-model evaluation set `env.taskset.paired_eval=true`, enumerate the desired `env.taskset.replicates_per_seed`, and request **one rollout per enumerated task** per visibility arm. The fixture seed controls readiness. The seed, replicate, generation, guild and seat index jointly derive a sampling seed for each role, matched across arms. Report the provider and runtime along with these seeds because GPU scheduling may affect reproducibility.

Set `env.export_donors` to a private directory while running independent donor histories. Each episode exports generation one's sealed public archive into a new SQLite file. Start a separate frozen evaluation for each visibility arm with `env.donor_snapshot` pointing at **the same file**. This runs one recipient generation with fresh characters. The trace receipt identifies the lineage by the SHA-256 of the file, and a paired recipient replicate by its seed and replicate. Private notes and credentials stay behind. The scorer rejects attempts to train on these recipients. Training gives independently sampled copies of the same task different history IDs. Multiple rows from one recipient or one history are dependent observations.
