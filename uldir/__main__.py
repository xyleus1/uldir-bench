import argparse
import json
import os
from pathlib import Path
import subprocess

from .race import GUILD_COUNTS, SEATS
from .results import compare, observations
from .scoreboard import score_realm


def main():
    parser = argparse.ArgumentParser(prog="python -m uldir")
    commands = parser.add_subparsers(dest="command", required=True)
    stage = commands.add_parser("stage", help="prepare private game realms on the allocated Linux host")
    stage.add_argument("--scale", choices=GUILD_COUNTS, required=True)
    stage.add_argument("--dry-run", action="store_true", help="print the deployment without starting it")
    stage.add_argument("--smoke-only", action="store_true", help="prepare a disposable single-player Taloc check")
    smoke = commands.add_parser("smoke", help="verify entry, Taloc, replay and reconnect on the disposable realm")
    smoke.add_argument("--manifest", type=Path, help="dedicated smoke.json from stage --smoke-only")
    smoke.add_argument("--timeout", type=int, default=600, help="seconds allowed for the diagnostic")
    for name, help_text in (("run", "run a frozen policy in Mythic Uldir"),
                            ("train", "train a shared policy across independent complete races")):
        launch = commands.add_parser(name, help=help_text)
        launch.add_argument("--scale", choices=GUILD_COUNTS, required=True, help="2 or 100 guilds per race")
        launch.add_argument("--dry-run", action="store_true", help="resolve the native configuration without playing")
    report = commands.add_parser("report", help="summarize recorded raid outcomes and review time")
    report.add_argument("directories", type=Path, nargs="+", metavar="RACE_DIR")
    handoff = commands.add_parser("handoff", help="check a race for a two-guild replay exchange and retained notes")
    handoff.add_argument("directory", type=Path, metavar="RACE_DIR")
    p = commands.add_parser("practice", help="run the offline scripted relay software check")
    p.add_argument("--directory", type=Path, help="retain the new board in this empty directory")
    p.add_argument("--seed", type=int, default=1)
    r = commands.add_parser("race", help="score one guild's operator-supplied Mythic Uldir realm log")
    r.add_argument("realm_log", type=Path)
    e = commands.add_parser("eval", help="compare paired race outcomes, clustered by donor history")
    e.add_argument("results", type=Path, nargs="+", help="vf-run episode JSONL or exported race rows")
    e.add_argument("--generation", type=int, choices=[1, 2], default=2)
    e.add_argument("--baseline", default="replay")
    e.add_argument("--treatment", default="forum")
    args = parser.parse_args()
    try:
        if args.command in ("run", "train"):
            from .launch import evaluate, train
            if not args.dry_run:
                private = Path(os.environ.get("ULDIR_PRIVATE", "~/.local/share/uldir/fixture")).expanduser()
                if args.command == "run" and not os.environ.get("ULDIR_REALMS"):
                    staged = private / "deployments" / args.scale / os.environ.get("ULDIR_ALLOCATION", "") / "realms.json"
                    if not staged.is_file():
                        raise ValueError(f"stage --scale {args.scale} on this host first or set ULDIR_REALMS")
                    os.environ["ULDIR_REALMS"] = str(staged.resolve())
                if not os.environ.get("ULDIR_REALMS"):
                    raise ValueError("set ULDIR_REALMS to a pool of fresh race manifests for training")
                if (private / "manuals").is_dir():
                    os.environ.setdefault("ULDIR_MANUALS", str((private / "manuals").resolve()))
            guilds = GUILD_COUNTS[args.scale]
            print(f"Mythic Uldir | {guilds} guilds per race | {guilds * SEATS} characters per race", flush=True)
            (train if args.command == "train" else evaluate)(args.scale, args.dry_run)
            return
        if args.command == "stage":
            from .stage import stage
            result = stage(args.scale, dry_run=args.dry_run, smoke_only=args.smoke_only)
        elif args.command == "smoke":
            from .smoke import smoke
            result = smoke(args.manifest, args.timeout)
        elif args.command == "handoff":
            from .handoff import handoff
            result = handoff(args.directory)
        elif args.command == "report":
            from .race_report import race_report
            result = [race_report(directory) for directory in args.directories]
        elif args.command == "practice":
            from .practice import practice
            result = practice(args.directory, args.seed)
        elif args.command == "race":
            with args.realm_log.open(encoding="utf-8-sig") as stream:
                result = score_realm(stream)
            if result["events"] == 0:
                raise ValueError("log contains no Mythic Uldir encounter events")
        else:
            def records():
                for path in args.results:
                    with path.open(encoding="utf-8-sig") as stream:
                        yield from (json.loads(line) for line in stream if line.strip())
            result = compare(observations(records(), args.generation), args.baseline, args.treatment)
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
