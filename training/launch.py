"""Compose Uldir's complete-race source with Prime RL's distributed launcher."""

import os
from pathlib import Path
import re
import shlex
import shutil
import tomllib
from urllib.parse import urlparse

from uldir.policy import CONTEXT_TOKENS, MODEL, PRECISION, REVISION, WEIGHT_BYTES
from uldir.race import DEFAULT_TIME_CAP, SEATS, resolve_guild_count
from .cluster import cache_snapshot, converted_dir, shared_path, verify_conversion


def recipe_config(scale, *, dry_run=False, fixture=False, guild_count=None, time_cap_seconds=DEFAULT_TIME_CAP,
                  difficulty="mythic"):
    from prime_rl.configs.rl import RLConfig

    here = Path(__file__).resolve().parent
    recipe_file = "relay.toml" if fixture else "race.toml"
    with (here / recipe_file).open("rb") as source:
        recipe = tomllib.load(source)
    orchestrator = recipe["orchestrator"]
    train = orchestrator["train"]
    source = train["source"][0]
    if not fixture:
        count = resolve_guild_count(scale, guild_count)
        source["env"].update(scale=scale, guild_count=count, time_cap_seconds=time_cap_seconds, difficulty=difficulty)
        seats_per_race = count * SEATS
        train["algo"]["seats_per_race"] = seats_per_race
        orchestrator["batch_size"] = train["group_size"] * seats_per_race
        address = os.environ.get("ULDIR_RL_WORKER_ADDRESS") or ("tcp://game-host:7251" if dry_run else "")
        endpoint = urlparse(address)
        if endpoint.scheme != "tcp" or not endpoint.hostname or not endpoint.port or endpoint.hostname in {
            "0.0.0.0", "localhost", "127.0.0.1", "::1", "*",
        } or endpoint.username or endpoint.path or endpoint.query or endpoint.fragment:
            raise ValueError("set ULDIR_RL_WORKER_ADDRESS to the reachable private TCP address of the WoW host")
        source["serve"]["address"] = address
    root = Path(os.environ.get("ULDIR_BENCH_DIR", here.parent)).resolve()
    prime = root / "upstream/prime-rl"
    recipe["slurm"]["project_dir"] = prime
    # Prime syncs its shared venv before pre_run_command. Reinstall the three local plugins afterwards.
    paths = " ".join("-e " + shlex.quote(str(p)) for p in (root, root / "environments/uldir", root / "upstream/msgboard"))
    recipe["slurm"]["pre_run_command"] = (
        f"uv pip install --no-deps --python .venv/bin/python {paths}\n"
        "srun --ntasks-per-node=1 --kill-on-bad-exit=1 .venv/bin/python -m training.cluster check-node"
    )
    if not fixture:
        recipe["slurm"]["pre_run_command"] += (
            '\nprintf "%s\\n" "$INFER_URLS" "$ADMIN_URLS" > "$CONFIG_DIR/uldir-backends.tmp"'
            '\nmv "$CONFIG_DIR/uldir-backends.tmp" "$CONFIG_DIR/uldir-backends"'
        )
    recipe["dry_run"] = dry_run
    if not dry_run:
        cache = shared_path("HF_HUB_CACHE")
        storage = shared_path("ULDIR_TRAIN_STORAGE")
        for path in (root, storage, cache):
            if not re.fullmatch(r"/[\w./-]+", str(path)):
                raise ValueError(f"Prime's Slurm template requires a shell-safe absolute path: {path}")
        if not (prime / ".venv/bin/python").exists() or shutil.which("sbatch") is None:
            raise ValueError("install the pinned Prime GPU environment on a Linux Slurm submission host")
        cache_snapshot(cache)
        verify_conversion(storage)
        if shutil.disk_usage(storage).free < 3 * WEIGHT_BYTES:
            raise ValueError("reserve 14.7 TB free for two retained DCP checkpoints plus one in progress")
        recipe["output_dir"] = storage / "runs"
        recipe["trainer"]["model"]["conversion_dir"] = converted_dir(storage)
        recipe["env_vars"]["HF_HUB_CACHE"] = str(cache)
        recipe["env_vars"]["ULDIR_TRAIN_STORAGE"] = str(storage)
        if partition := os.environ.get("ULDIR_SLURM_PARTITION"):
            recipe["slurm"]["partition"] = partition
    config = RLConfig.model_validate(recipe)
    vllm = config.inference.vllm
    if (config.trainer.model.name, config.orchestrator.model.name, vllm.model) != (MODEL,) * 3:
        raise ValueError("all trainer, inference and policy clients must use the pinned flagship model")
    if (vllm.revision, vllm.tokenizer_revision) != (REVISION, REVISION):
        raise ValueError("rollout weights and tokenizer must use the pinned revision")
    if vllm.dtype != PRECISION or config.trainer.model.optimization_dtype != PRECISION:
        raise ValueError("training and rollout inference must use the BF16 base")
    if config.orchestrator.renderer.name != "qwen3.8" or config.trainer.model.seq_len != CONTEXT_TOKENS:
        raise ValueError("incompatible renderer or training context")
    return config


def launch(scale, dry_run=False, fixture=False, *, guild_count=None, time_cap_seconds=DEFAULT_TIME_CAP,
           difficulty="mythic"):
    if not dry_run:
        # huggingface_hub reads HF_HUB_OFFLINE at import. Check this before any Prime imports.
        os.environ["HF_HUB_OFFLINE"] = "1"
    config = recipe_config(scale, dry_run=dry_run, fixture=fixture, guild_count=guild_count,
                           time_cap_seconds=time_cap_seconds, difficulty=difficulty)
    if not dry_run:
        from huggingface_hub import constants
        if not constants.HF_HUB_OFFLINE or Path(constants.HF_HUB_CACHE).resolve() != shared_path("HF_HUB_CACHE"):
            raise ValueError("start a fresh process with HF_HUB_OFFLINE=1 and the prepared HF_HUB_CACHE")
    from prime_rl.entrypoints.rl import rl, rl_slurm
    if dry_run:
        # Render upstream's real job without its live run cleanup or pre-download.
        rl_slurm(config)
    else:
        rl(config)
