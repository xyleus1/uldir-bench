"""Render isolated realm projects without creating containers or reading game files."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def main():
    world = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("core", nargs="?", type=Path, default=world.parent / "upstream/havencore")
    size = parser.add_mutually_exclusive_group()
    size.add_argument("--scale", choices=("test", "real"), default="test")
    size.add_argument("--count", type=int, help="render a custom number of projects for an infrastructure check")
    parser.add_argument("--names-only", action="store_true", help="list validated project names for provisioning")
    args = parser.parse_args()
    if __package__ in (None, ""):
        sys.path.insert(0, str(world.parent))
    from uldir.race import GUILD_COUNTS
    count = args.count if args.count is not None else GUILD_COUNTS[args.scale]
    if count < 1:
        parser.error("--count must be positive")
    env = dict(os.environ, ULDIR_PRIVATE="/unused/uldir-topology", DB_ROOT_PASSWORD="config_only")
    for n in range(1, count + 1):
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
        print(project if args.names_only else f"{project} {spec['volumes']['mysql_data']['name']} {network}")
    if not args.names_only:
        print(f"{count} isolated projects; 0 host ports published")


if __name__ == "__main__":
    main()
