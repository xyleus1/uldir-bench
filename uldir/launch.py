"""Entrypoints for the same race in Verifiers evaluation and Prime RL training."""

import json
from pathlib import Path
import tomllib


def evaluate(scale, dry_run):
    try:
        from verifiers.v1.cli.run import main as vf_run
        from uldir_raid import RaidEnv  # Verify plugin discovery before opening a live worker.
    except ImportError as exc:
        raise ValueError(f"install the pinned Verifiers and Uldir environment packages ({exc})") from exc
    config = Path(__file__).resolve().with_name("race.toml")
    if not config.is_file():
        config = config.parent.parent / "configs/uldir/race.toml"
    vf_run(["@", str(config), "--env.scale", scale] + (["--dry-run"] if dry_run else []))


def train(scale, dry_run):
    try:
        from prime_rl.configs.rl import RLConfig
        from prime_rl.utils.config import dump_resolved_config
        import training
    except ImportError as exc:
        raise ValueError(f"install the pinned Prime RL training environment ({exc})") from exc
    with Path(training.__file__).with_name("race.toml").open("rb") as source:
        recipe = tomllib.load(source)
    # Set the source before Prime serializes the environment for remote rollout workers.
    recipe["orchestrator"]["train"]["source"][0]["env"]["scale"] = scale
    config = RLConfig.model_validate(recipe)
    if dry_run:
        target = config.run_dir / "configs" / "rl.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("x", encoding="utf-8") as dest:
            json.dump(dump_resolved_config(config), dest, indent=2)
        print(f"Resolved Prime RL training configuration at {target}")
        return
    from prime_rl.entrypoints.rl import rl
    rl(config)
