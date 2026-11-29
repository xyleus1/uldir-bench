"""Entrypoints for the same race in Verifiers evaluation and Prime RL training."""

import os
from pathlib import Path
import re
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
    from .inference import check_inference, inference_url
    from .policy import MODEL
    with config.open("rb") as source:
        if tomllib.load(source)["model"] != MODEL:
            raise ValueError("race recipe differs from the pinned policy")
    url = inference_url()
    served = os.environ.get("ULDIR_SERVED_MODEL") or MODEL
    if served != MODEL and not re.fullmatch(r"uldir-[0-9a-f]{64}", served):
        raise ValueError("ULDIR_SERVED_MODEL must select the flagship base or a content-addressed Uldir adapter")
    if not dry_run:
        served = check_inference(url, served_model=served)["served_model"]
    vf_run(["@", str(config), "--env.scale", scale, "--model", served, "--client.base-url", url]
           + (["--dry-run"] if dry_run else []))


def train(scale, dry_run):
    try:
        from training.launch import launch
        launch(scale, dry_run)
    except ImportError as exc:
        raise ValueError(f"install the pinned Prime RL training environment ({exc})") from exc
