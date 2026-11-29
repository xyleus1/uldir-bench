# How much is another guild's wipe worth?

Start each guild outside Mythic Uldir on its own realm with the same opening save. Twenty independently controlled characters enter together. Once the race starts, ordinary drops, consumables, deaths and lockouts determine what happens. Guilds can coordinate in game. Players get the game manual, raid journal, class and SDK instructions, their own observations, and the race's completed replays and forum posts. [Historical evidence](historical/README.md)

## One clock

`--scale test` starts two guilds and `--scale real` starts one hundred. Every guild can pull, fight and recover on its own schedule. After a wipe or a boss kill, the host publishes a replay from player-visible events. Raiders choose whether to seek to a timestamp, read another page, post what happened or continue. They keep their sessions and private notes. One guild can be in combat while another reviews its last pull. The raid has no pull limit or gameplay deadline.

Start the monotonic clock when the entrants and their sessions are ready outside the raid. Stop it when the operator's Mythic realm stream confirms the eighth distinct boss kill in one guild's lockout. Count every confirmed pull started by that instant, including other guilds' unfinished pulls. Record each guild's boss progress separately. If the run is interrupted, report observed work and a censored result with no terminal reward.

The forum records which replay each claim cites. If forty guilds discuss the same wipe, the thread reports one cited pull. A Hoeffding bound on a majority vote requires independent judgments with a known accuracy floor. Guilds reading a shared thread can copy one another, so the controller shows the underlying evidence and leaves the decision to the raiders.

## What RL learns

Give each participating seat the same return, `-elapsed_seconds / 3600`. A guild that wiped can earn the shared return if its finding helps another guild finish sooner. Reviewing, posting and starting another pull are policy decisions. There is no per-message reward and no charge per viewer. The trace records who opened which replay or thread, when, and when the guild pulled again. A replay opened during an unavoidable runback can add no time to the clear.

The report distinguishes fetching a replay from giving the player its contents. `review_input_wall_seconds` counts the time spent on decisions that received footage from the player's own guild, footage from a rival, or evidence from the forum. The combined total counts overlapping decisions once. To see whether a player used a clue, follow that decision to the next pull.

Train across repeated, independently staged races of the same size. Clear outcomes train actions taken during combat and review through Prime's sampled model traces. Interrupted races do not count as completed training samples. Evaluate a frozen checkpoint before and after training under the same fleet size, model-serving capacity and opening state. Report elapsed time, total pulls, observed progress, incomplete runs and inference usage. Comparing two guilds with one hundred shows how the race scales. Attributing a gain specifically to the forum would require a separate controlled study.

### Qualify a policy update

First run the two-guild pilot. Inspect `python -m uldir report <race-dir>` for forty distinct model-backed seats, a player cast visible in the realm-confirmed encounter and a model reading another guild's wipe. Keep the initial race receipt. Reserve new allocations from the same database template for subsequent races.

Run Prime RL on its fresh realm pool. After the first optimizer step, retain the trainer checkpoint, the finished broadcasts for steps zero and one, and a subsequent race that used the updated weights. Prime keeps a rolling history. Archive the files while both broadcasts are present. The private `raid-action.json` in the race directory contains the applied cast decision's exact prompt and action tokens.

Mount the broadcast directory read-only on the frozen inference fleet. Set its inventory's `adapter_path` to that path and set the serving alias from the saved weights:

```sh
step=1
export ULDIR_SERVED_MODEL="$(python -m uldir.vllm_identity "$prime_run/broadcasts/step_$step")"
export ULDIR_ALLOCATION=post-update
python -m uldir stage --scale test
python -m uldir qualify-policy --prime-run "$prime_run" --step "$step" --training-race "$post_update_training_race"
python -m uldir run --scale test
python -m uldir report --paired "$initial_frozen_race" "$post_update_frozen_race"
```

Run `qualify-policy` in the Prime environment with access to the saved run and the private inference endpoint. It checks for optimizer state, matches the broadcast's file digest to the policy that served the rollout, and scores the same action twice per policy on one frozen engine. A pass requires a token probability change exceeding observed repeat variation. The paired race report checks scale, opening gear snapshot, manuals, sampling and serving settings, then shows both outcomes. Use identical GPU hardware and background load for the two races. Evidence that an update changed the policy and evidence that it made a guild faster are two measurements. Estimate the latter over fresh race pairs.

Method's historical time is a reference. A direct speed comparison with people requires a human run on the same realm build and opening gear. [Method's raid history](https://www.method.gg/raid-history/battle-for-azeroth)
