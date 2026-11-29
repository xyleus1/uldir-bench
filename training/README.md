# Train the raid policy

Use the Linux environment worker, ordinary BfA player connections and fresh entrance realms described in [world staging](../world/README.md). Each rollout is a complete race. Prime RL runs two independently sampled races in sequence and compares their returns. At test size two guilds play at once. At real size one hundred play at once. Stage two fresh starts per group in the manifest pool. Every race has its own forum and lockouts.

From the Uldir checkout on the GPU worker:

```sh
bench="$(pwd)"
prime="$bench/upstream/prime-rl"
git submodule update --init upstream/prime-rl upstream/msgboard
git -C "$prime" -c url.https://github.com/.insteadOf=git@github.com: submodule update --init --recursive
(cd "$prime" && uv sync --frozen --extra gpu)
uv pip install --python "$prime/.venv/bin/python" --no-deps -e . -e environments/uldir -e upstream/msgboard
docker build -t uldir-seat:local runtime
. "$prime/.venv/bin/activate"
python -m uldir train --scale test --dry-run
```

Set `ULDIR_REALMS` to the fresh manifest pool on each environment worker, put the seat image on every Docker host, and remove `--dry-run` to train. The recipe starts one inference GPU and one trainer GPU with shared checkpoint storage. Measure serving capacity on the two-guild race before sizing a hundred-guild deployment. [Training recipe](race.toml)

### What gets an update

Every seat receives the race return `-elapsed_seconds / 3600` after one guild clears all eight bosses in its own lockout. An interrupted race produces a censored receipt. Prime's GRPO centers returns across the group. When the clear times differ, the faster race gets a positive advantage and the slower race gets a negative one. If both returns are equal, this objective supplies no advantage.

Prime's IPO loss updates a rank-32 LoRA adapter on Qwen3-8B. Combat actions, opening a replay, posting a finding and choosing to pull again all produce sampled tokens. The trainer uses the rollout log probabilities and masks replies that missed the decision window. The frozen base and trainable adapter serve all twenty roles. [Prime RL algorithms](https://github.com/PrimeIntellect-ai/prime-rl/blob/v0.11.0/docs/algorithms.md)

Prime Agent compacts long conversations within the same character session. The model server and trainer use a 16,384-token window. If an executed decision would be truncated or a seat has no trainable actions, the game result stays in the receipt and the race is excluded from training. The guild's written notes and the public replays remain available after compaction.

### What gets saved

Each race writes an action log, its board and a result under `$ULDIR_RUNS/<race_id>/` (default `outputs/races`). The log links decisions to player traces, clock times and the footage or thread consulted. Use `python -m uldir report outputs/races/<race_id>` to read the result. [Offline relay regression fixture](relay.md)
