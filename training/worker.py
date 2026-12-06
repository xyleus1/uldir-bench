"""Run Prime's external environment pool beside the WoW clients and realm journals."""

import argparse
import json
import os
from pathlib import Path
import time

from uldir.policy import MODEL
from uldir.race import GUILD_COUNTS, resolve_guild_count


def worker_config(config_dir):
    from prime_rl.configs.env_worker_pool import EnvWorkerPoolConfig

    config_dir = Path(config_dir).resolve()
    cfg = json.loads((config_dir / "orchestrator.json").read_text())
    source, = cfg["train"]["source"]
    scale = source["env"]["scale"]
    if cfg["model"]["name"] != MODEL or scale not in GUILD_COUNTS or not source["serve"].get("address"):
        raise ValueError("expected a resolved flagship raid config with an external worker address")
    pool = EnvWorkerPoolConfig.model_validate({"env": source["env"], "serve": source["serve"]})
    return cfg, pool, scale


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config_dir", type=Path, help="resolved attempt directory printed by the Slurm submitter")
    args = parser.parse_args()
    directory = args.config_dir.resolve()
    from .cluster import cache_snapshot, shared_path
    os.environ["HF_HUB_OFFLINE"] = "1"
    cache_snapshot(shared_path("HF_HUB_CACHE"))
    cfg, pool, scale = worker_config(directory)
    from uldir.realm_bridge import lease_realms
    realms = os.environ.get("ULDIR_REALMS")
    if not realms:
        raise SystemExit("set ULDIR_REALMS to your private game host's fresh race manifest pool")
    private = Path(os.environ.get("ULDIR_PRIVATE", "~/.local/share/uldir/fixture")).expanduser()
    manuals = Path(os.environ.get("ULDIR_MANUALS", private / "manuals"))
    if not all((manuals / name).is_file() for name in ("manual.txt", "journal.txt", "abilities.txt", "sdk.txt")):
        raise SystemExit("set ULDIR_MANUALS to the player references produced by stage on the game host")
    os.environ["ULDIR_MANUALS"] = str(manuals.resolve())
    with lease_realms(Path(realms), resolve_guild_count(scale, pool.env.guild_count)):
        pass

    allocation = directory / "uldir-backends"
    print(f"Waiting for inference node assignments in {allocation}", flush=True)
    while not allocation.exists():
        time.sleep(2)
    router, backends = allocation.read_text().splitlines()
    if len(router.split()) != 1 or len(set(backends.split())) != 8:
        raise ValueError("the assigned rollout replica must have one router and eight distinct DP servers")
    os.environ.update(ULDIR_POLICY_MODE="training", INFER_URLS=router, ADMIN_URLS=backends)
    os.environ.setdefault("ULDIR_RUNS", str(Path(cfg["output_dir"]) / "races"))

    from prime_rl.entrypoints.env_worker_pool import run_pool
    run_pool(pool)


if __name__ == "__main__":
    main()
