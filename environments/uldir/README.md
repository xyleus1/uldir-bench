# Uldir relay

Two runners reach opposite sockets at different times. Each decides how long to wait. A third player handles the blast after the paired deposits. A failed pull gives the guild another observation. Its players keep their sessions, notes and replays for the next attempt.

This is the executable practice task for the Mythic Uldir experiment. The full raid starts outside the entrance with twenty characters and ends when one guild has all eight kills in its own lockout. Bringing ordinary BfA characters through that entrance is still an open integration milestone. [Realm setup](../../world/README.md) · [Historical roster](../../historical/README.md)

## Run the practice task

Install the pinned Verifiers packages and build the seat image from the repository root. The base configuration uses two guilds of three seats, at most three pulls per guild per generation, and a local inference service. The second configuration selects Alibaba's dated Qwen3.8-Max endpoint for all seats. [Installation](../../training/README.md) · [Model release ledger](https://www.alibabacloud.com/help/en/model-studio/newly-released-models)

```sh
docker build -t uldir-seat:local runtime
vf-run @ environments/uldir/pilot.toml --dry-run
vf-run @ environments/uldir/pilot.toml @ configs/uldir/qwen3.8-max.toml --dry-run
```

For a hosted run, set `DASHSCOPE_API_KEY` on the environment worker and omit `--dry-run`. Select visibility with `--env.arm private`, `--env.arm replay` or `--env.arm forum`. Keep the model, guild count and sampling settings the same across those three runs. Each guild retains its own notes in every arm.

Verifiers discovers `RelayTaskset` and `RelayEnv` from the installed `uldir-relay` package. The environment opens one Prime Agent interaction per seat, takes the guilds' decisions, resolves the relay and publishes evidence between pulls. The taskset owns the seeds. The board toolset enforces which replays each seat can read. This follows the Python package structure used by Prime's Eleusis residency environment. [Taskset and runner](uldir_relay/taskset.py) · [Board tools](uldir_relay/board.py) · [Eleusis](https://github.com/PrimeIntellect-ai/residency-environments/tree/ad26e16be16bb87db9b974d8873c298c91aad13c/environments/eleusis)

In the forum arm, a player can attach a post or a proposed test to an existing finding with `reply_to`. Call `board.thread_evidence` with the root message ID to count posts, citations and distinct replays in the visible thread. Forty replies pointing to the same wipe contribute one replay. Shared routes, notes and replays can correlate even separate attempts. The evaluator computes uncertainty over independent donor histories. [Board implementation](../../uldir/forum.py) · [Paired evaluator](../../uldir/results.py)
