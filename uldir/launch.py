"""Entrypoints for the same race in Verifiers evaluation and Prime RL training."""

import os
from pathlib import Path
import tomllib

from .race import DEFAULT_TIME_CAP, resolve_guild_count


def evaluate(scale, dry_run, *, guild_count=None, time_cap_seconds=DEFAULT_TIME_CAP, arm="forum", difficulty="mythic",
             output_dir=None):
    count = resolve_guild_count(scale, guild_count)
    try:
        from verifiers.v1.cli.run import main as vf_run
        from uldir_raid import RaidEnv  # noqa: F401 - check the plugin export before launching a worker.
    except ImportError as exc:
        raise ValueError(f"install the pinned Verifiers and Uldir environment packages ({exc})") from exc
    config = Path(__file__).resolve().with_name("race.toml")
    if not config.is_file():
        config = config.parent.parent / "configs/uldir/race.toml"
    from .inference import check_inference, inference_url
    from .policy import ADAPTER_ALIAS, MODEL
    with config.open("rb") as source:
        if tomllib.load(source)["model"] != MODEL:
            raise ValueError("race recipe differs from the pinned policy")
    url = inference_url()
    served = os.environ.get("ULDIR_SERVED_MODEL") or MODEL
    if served != MODEL and not ADAPTER_ALIAS.fullmatch(served):
        raise ValueError("ULDIR_SERVED_MODEL must select the flagship base or a content-addressed Uldir adapter")
    if not dry_run:
        served = check_inference(url, served_model=served)["served_model"]
    arguments = [
        "@", str(config),
        "--env.scale", scale,
        "--env.guild-count", str(count),
        "--env.time-cap-seconds", str(time_cap_seconds),
        "--env.arm", arm,
        "--env.difficulty", difficulty,
        "--model", served,
        "--client.base-url", url,
    ]
    if dry_run:
        arguments.append("--dry-run")
    if output_dir is not None:
        arguments.extend(("--output-dir", str(output_dir)))
        if not dry_run:
            os.environ["ULDIR_RUNS"] = str(output_dir / "races")
    vf_run(arguments)


def train(scale, dry_run, *, guild_count=None, time_cap_seconds=DEFAULT_TIME_CAP, difficulty="mythic"):
    try:
        from training.launch import launch
        launch(scale, dry_run, guild_count=guild_count, time_cap_seconds=time_cap_seconds, difficulty=difficulty)
    except ImportError as exc:
        raise ValueError(f"install the pinned Prime RL training environment ({exc})") from exc
