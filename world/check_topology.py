"""Render isolated realm projects without creating containers or reading game files."""

import argparse
import json
import os
import subprocess
from pathlib import Path


def main():
    world = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("core", nargs="?", type=Path, default=world.parent / "upstream/havencore")
    parser.add_argument("--count", type=int, default=24)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    env = dict(os.environ, ULDIR_PRIVATE="/unused/uldir-topology", DB_ROOT_PASSWORD="config_only")
    for n in range(1, args.count + 1):
        project = f"uldir-g{n:02d}"
        cmd = ["docker", "compose", "-p", project, "-f", args.core / "docker-compose.yml",
               "-f", world / "compose.yml", "--profile", "tools", "config", "--format", "json"]
        spec = json.loads(subprocess.check_output(cmd, env=env))
        for service, config in spec["services"].items():
            if config.get("ports") or config.get("container_name"):
                raise ValueError(f"{project}/{service} has published ports or a shared container name")
        for key, volume in spec["volumes"].items():
            if volume["name"] != f"{project}_{key}":
                raise ValueError(f"{project} shares volume {key}")
        network = spec["networks"]["default"]["name"]
        if network != f"{project}_default" or spec["services"]["bnetserver"]["network_mode"] != "service:worldserver":
            raise ValueError(f"{project} has unexpected networking")
        print(project, spec["volumes"]["mysql_data"]["name"], network)
    print(f"{args.count} isolated projects; 0 host ports published")


if __name__ == "__main__":
    main()
