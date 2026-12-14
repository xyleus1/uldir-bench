import argparse
import json
import os
from pathlib import Path
import subprocess

from .race import DEFAULT_TIME_CAP, GUILD_COUNTS, SEATS
from .results import compare, observations
from .scoreboard import score_realm


def _positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def _agents(text):
    value = _positive_int(text)
    if value % SEATS:
        raise argparse.ArgumentTypeError(f"use a multiple of {SEATS} agents for whole guilds")
    return value


def _raid_options(parser, *, timed=True):
    preset = parser.add_mutually_exclusive_group(required=True)
    preset.add_argument("--mode", choices=("test", "live"), help="2 or 100 guilds by default")
    preset.add_argument("--scale", choices=GUILD_COUNTS, help="legacy name for the test or live preset")
    parser.add_argument("--agents", type=_agents, metavar="N", help=f"total agents in groups of {SEATS}")
    parser.add_argument("--difficulty", choices=("mythic",), default="mythic")
    parser.add_argument("--dry-run", action="store_true", help="resolve the configuration without starting")
    if timed:
        parser.add_argument("--time-cap", type=_positive_int, default=DEFAULT_TIME_CAP, metavar="SECONDS",
                            help=f"maximum gameplay time per race (default: {DEFAULT_TIME_CAP})")


def _parser():
    parser = argparse.ArgumentParser(prog="python -m uldir")
    commands = parser.add_subparsers(dest="command", required=True)
    stage = commands.add_parser("stage", help="prepare private game realms on the allocated Linux host")
    _raid_options(stage, timed=False)
    provision = stage.add_mutually_exclusive_group()
    provision.add_argument("--smoke-only", action="store_true", help="prepare a disposable single-player Taloc check")
    provision.add_argument("--realms-only", action="store_true", help="stage race realms for Prime's own inference workers")
    stage.add_argument("--capacity-rehearsal", action="store_true", help="mark a disposable CPU-only two-guild allocation")
    smoke = commands.add_parser("smoke", help="verify entry, Taloc, replay and reconnect on the disposable realm")
    smoke.add_argument("--manifest", type=Path, help="dedicated smoke.json from stage --smoke-only")
    smoke.add_argument("--timeout", type=int, default=600, help="seconds allowed for the diagnostic")
    capacity = commands.add_parser("capacity-rehearsal", help="exercise forty clients and measure the private game host")
    capacity.add_argument("--manifest", type=Path, required=True, help="realms.json from stage --capacity-rehearsal")
    capacity.add_argument("--output-dir", type=Path, required=True, help="new directory for the rehearsal evidence")
    run = commands.add_parser("run", help="run a frozen policy in Mythic Uldir")
    _raid_options(run)
    run.add_argument("--forum", choices=("on", "off"), default="on", help="off limits replays to your own guild")
    run.add_argument("--realms", type=Path, help="staged realms.json or fresh manifest pool")
    run.add_argument("--output-dir", type=Path, help="write Verifiers runs and race records under this directory")
    train = commands.add_parser("train", help="train a shared policy across independent complete races")
    _raid_options(train)
    benchmark = commands.add_parser("benchmark", help="compare a matched pair of frozen races with and without a forum")
    _raid_options(benchmark)
    benchmark.add_argument("--forum-realms", type=Path, required=True, help="fresh staged manifest for the forum arm")
    benchmark.add_argument("--no-forum-realms", type=Path, required=True, help="fresh staged manifest for the private arm")
    benchmark.add_argument("--output-dir", type=Path, help="new directory for the two races and comparison")
    report = commands.add_parser("report", help="summarize recorded raid outcomes and review time")
    report.add_argument("directories", type=Path, nargs="+", metavar="RACE_DIR")
    report.add_argument("--paired", action="store_true", help="check matched base and trained race settings")
    handoff = commands.add_parser("handoff", help="check a race for a two-guild replay exchange and retained notes")
    handoff.add_argument("directory", type=Path, metavar="RACE_DIR")
    qualify = commands.add_parser("qualify-policy", help="verify a committed Prime update on a saved raid action")
    qualify.add_argument("--prime-run", required=True, type=Path, help="Prime run directory with checkpoints and broadcasts")
    qualify.add_argument("--step", required=True, type=int)
    qualify.add_argument("--training-race", required=True, type=Path, help="post-update race with tokenized cast evidence")
    practice = commands.add_parser("practice", help="run the offline scripted relay software check")
    practice.add_argument("--directory", type=Path, help="retain the new board in this empty directory")
    practice.add_argument("--seed", type=int, default=1)
    race = commands.add_parser("race", help="score one guild's operator-supplied Mythic Uldir realm log")
    race.add_argument("realm_log", type=Path)
    compare_races = commands.add_parser("eval", help="compare paired race outcomes, clustered by donor history")
    compare_races.add_argument("results", type=Path, nargs="+", help="vf-run episode JSONL or exported race rows")
    compare_races.add_argument("--generation", type=int, choices=[1, 2], default=2)
    compare_races.add_argument("--baseline", default="replay")
    compare_races.add_argument("--treatment", default="forum")
    return parser


def _launch_race(args, guilds):
    from .launch import evaluate, train

    if not args.dry_run:
        private = Path(os.environ.get("ULDIR_PRIVATE", "~/.local/share/uldir/fixture")).expanduser()
        if args.command == "run":
            if args.realms is not None:
                os.environ["ULDIR_REALMS"] = str(args.realms.expanduser().resolve(strict=True))
            elif not os.environ.get("ULDIR_REALMS"):
                allocation = os.environ.get("ULDIR_ALLOCATION", "")
                staged = private / "deployments" / args.scale / allocation / "realms.json"
                if not staged.is_file():
                    raise ValueError(f"stage --scale {args.scale} on this host first or pass --realms")
                os.environ["ULDIR_REALMS"] = str(staged.resolve())

        manuals = private / "manuals"
        if manuals.is_dir():
            os.environ.setdefault("ULDIR_MANUALS", str(manuals.resolve()))

    print(f"Mythic Uldir | {guilds} guilds | {guilds * SEATS} agents | {args.time_cap}s cap", flush=True)
    settings = dict(guild_count=guilds, time_cap_seconds=args.time_cap, difficulty=args.difficulty)
    if args.command == "train":
        train(args.scale, args.dry_run, **settings)
    else:
        if args.output_dir is not None:
            settings["output_dir"] = args.output_dir.expanduser().resolve()
        evaluate(args.scale, args.dry_run, arm="forum" if args.forum == "on" else "private", **settings)


def main():
    parser = _parser()
    args = parser.parse_args()
    try:
        if args.command in ("stage", "run", "train", "benchmark"):
            args.scale = args.scale or ("real" if args.mode == "live" else "test")
            guilds = GUILD_COUNTS[args.scale] if args.agents is None else args.agents // SEATS
        if args.command in ("run", "train"):
            _launch_race(args, guilds)
            return
        if args.command == "stage":
            from .stage import stage
            if args.smoke_only and args.agents is not None:
                raise ValueError("--smoke-only uses one diagnostic player and does not accept --agents")
            result = stage(args.scale, dry_run=args.dry_run, smoke_only=args.smoke_only, realms_only=args.realms_only,
                           guild_count=guilds, difficulty=args.difficulty, capacity_rehearsal=args.capacity_rehearsal)
        elif args.command == "benchmark":
            from .benchmark import benchmark
            result = benchmark(args.scale, guild_count=guilds, difficulty=args.difficulty, time_cap_seconds=args.time_cap,
                               forum_realms=args.forum_realms, no_forum_realms=args.no_forum_realms,
                               directory=args.output_dir, dry_run=args.dry_run)
        elif args.command == "qualify-policy":
            from .qualify import qualify
            result = qualify(args.prime_run, args.step, args.training_race)
        elif args.command == "smoke":
            from .smoke import smoke
            result = smoke(args.manifest, args.timeout)
        elif args.command == "capacity-rehearsal":
            from .rehearsal import rehearse
            result = rehearse(args.manifest, args.output_dir)
        elif args.command == "handoff":
            from .handoff import handoff
            result = handoff(args.directory)
        elif args.command == "report":
            from .race_report import race_report
            if args.paired:
                from .qualify import paired_reports
                result = paired_reports(args.directories)
            else:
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
