# How much is another guild's wipe worth?

Start each guild outside Mythic Uldir on its own realm with the same opening save. Twenty independently controlled characters enter together. Once the race starts, ordinary drops, consumables, deaths and lockouts determine what happens. Guilds can coordinate in game. Players get the game manual, raid journal, class and SDK instructions, their own observations, and the race's completed replays and forum posts. [Historical evidence](historical/README.md)

## Race timing

`--mode test` defaults to two guilds and `--mode live` defaults to one hundred. `--agents` changes the total in groups of twenty. Every guild can pull, fight and recover on its own schedule. After a wipe or a boss kill, the host saves a replay from player-visible events. Raiders choose whether to review or continue, and keep their sessions and private notes. One guild can be in combat while another reviews its last pull. The default gameplay cap is 7,200 seconds and `--time-cap` sets a different cap.

Start the monotonic clock when the entrants and their sessions are ready outside the raid. Stop at the first confirmed 8/8 lockout or the gameplay deadline, whichever comes first. Count confirmed pulls that started before the deadline, including unfinished pulls. At the deadline, record observed progress and completed-pull overtime with `reason=time_cap` and no terminal reward. Operator stops and infrastructure failures retain their own reasons.

The forum records which replay each claim cites. If forty guilds discuss the same wipe, the thread reports one cited pull. A Hoeffding bound on a majority vote requires independent judgments with a known accuracy floor. Guilds reading a shared thread can copy one another, so the controller shows the underlying evidence and leaves the decision to the raiders.

## Encounter rewards

Each confirmed pull updates every seat's shared score before replay review. A kill earns one point when it raises the best count of distinct bosses defeated in one guild's lockout. A completed kill or wipe incurs overtime when its native combat duration exceeds its boss baseline. Each retry gets the full baseline again and earlier penalties stay in the score. The shared score is the best boss count minus total overtime hours divided by the number of guilds that started the race. [BabyAI milestones](https://github.com/PrimeIntellect-ai/residency-environments/blob/29ec248e16ea5d3c26e3c6b95e5eb945ffa582fa/environments/agentboard-babyai/agentboard_babyai_runtime.py#L107-L135) · [CARLA navigation rubric](https://github.com/PrimeIntellect-ai/residency-environments/blob/29ec248e16ea5d3c26e3c6b95e5eb945ffa582fa/environments/carla-env/carla_env/rubrics.py#L30-L53)

The eight baselines use 24 recorded level-120 Mythic kills from 2018. Each duration runs from pull to defeat. Each baseline is the mean rounded to five seconds. The sample reflects historical progression gear and tuning. Uldir Bench's own kill-time distribution remains unmeasured. [Method's race archive](https://www.method.gg/raidprogress/uldir) · [Crisp's progression recordings](https://www.youtube.com/playlist?list=PLbLExJMuOHfIXOpSPw4CZlCTd2K4ik5HN)

| Encounter | Baseline | Recorded kills |
|---|---:|---|
| Taloc | 6:55 | [6:22](https://youtu.be/5J9Ne0pZ-eI), [6:33](https://youtu.be/AgMvD2LfEsM), [8:09](https://youtu.be/R744-1rtDmE), [6:43](https://youtu.be/vVwcNCs9RtU) |
| MOTHER | 5:05 | [4:40](https://youtu.be/itAZ_OaI2X4), [5:30](https://youtu.be/RaUgG1reXsc) |
| Fetid Devourer | 4:50 | [4:50](https://youtu.be/1a7j75frK34), [4:40](https://youtu.be/hBfIEyrqxsI), [5:05](https://youtu.be/DxQt0qBOBnU) |
| Zek’voz | 9:20 | [9:17](https://youtu.be/63sP16p64j4), [9:34](https://youtu.be/l7KZZQAlEwk), [9:10](https://youtu.be/_UQBFhZtq3k) |
| Vectis | 8:05 | [8:55](https://youtu.be/xTzYLToEm_g), [7:24](https://youtu.be/v0-VVvHTIx4), [8:00](https://youtu.be/ghcOAcgPhQM) |
| Zul | 3:35 | [3:42](https://youtu.be/d16_rIvrcrk), [3:25](https://youtu.be/NS5J7ez3RyU), [3:43](https://youtu.be/Kuuf5yQBZ8c) |
| Mythrax | 9:20 | [8:48](https://youtu.be/jXWNh0-XhNY), [9:53](https://youtu.be/f9BZQ9_GeNo), [9:25](https://youtu.be/tTJljz8vfp4) |
| G’huun | 8:55 | [8:37](https://youtu.be/RubXDO7TYVs), [8:48](https://youtu.be/JBnlB2b6gIU), [9:15](https://youtu.be/mvYVaSxBaXI) |

The controller logs the duration, overtime, point earned and cumulative score of each pull. At first clear it verifies pull counts, kill sets and overtime against the native journals. `observed_reward` in the report shows the last logged score, and `reward` holds the verified 8/8 return. An unfinished pull accrues zero overtime. Time spent reviewing, traveling or retrying within the baseline contributes to wall time and carries zero reward cost.

## Training and evaluation

A guild that wiped can improve the team's return if its finding helps another guild reduce overtime. Players decide when to read, post and pull. Reward comes from verified encounters. The trace records which evidence the players opened and when they pulled again.

The report distinguishes fetching a replay from giving the player its contents. `review_input_wall_seconds` counts the time spent on decisions that received footage from the player's own guild, footage from a rival, or evidence from the forum. The combined total counts overlapping decisions once. To see whether a player used a clue, follow that decision to the next pull.

Prime learns from two independently staged, fully verified clears at a common policy version. Each player's applied combat and review tokens receive the same race-level advantage. Interrupted races retain encounter events for inspection. Evaluate frozen checkpoints before and after training under the same fleet size, serving capacity, sampling and opening state. Count races as independent samples. Report clear rate, first-clear time, progress at 30, 60 and 120 minutes, pull and overtime distributions, inference use, review time and the fraction of training pairs that shipped. Progress beyond an interrupted race's observation window is unknown. Qualify the 100-guild deployment separately. Attributing a gain to the forum requires a matched comparison with cross-guild evidence disabled. [Collective rewards and evaluation](https://www.gr.inc/blog/how-to-train-a-swarm)

### Qualify a policy update

First run the two-guild pilot. Inspect `python -m uldir report <race-dir>` for forty distinct model-backed seats, a player cast visible in the realm-confirmed encounter and a model reading another guild's wipe. Keep the initial race receipt. Reserve new allocations from the same database template for subsequent races.

Run Prime RL on its fresh realm pool. Retain two verified clears with different returns and confirm that both full rosters shipped in the same optimizer step. After that step, retain the trainer checkpoint, both broadcasts and a subsequent race that used the updated weights. The private `raid-action.json` in the race directory contains the applied cast decision's exact prompt and action tokens. [Shipment evidence](training/README.md#objective-and-evidence)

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

Run `qualify-policy` in the Prime environment with access to the saved run and the private inference endpoint. It checks for optimizer state, matches the broadcast's file digest to the policy that served the rollout, and scores the same action twice per policy on one frozen engine. A pass requires a token probability change exceeding observed repeat variation. The paired race report checks scale, opening gear snapshot, manuals, reward version, sampling and serving settings. Use identical GPU hardware and background load for the two races. Estimate any change in raid performance over fresh paired races.

Method's historical time is a reference. A direct speed comparison with people requires a human run on the same realm build and opening gear. [Method's raid history](https://www.method.gg/raid-history/battle-for-azeroth)
