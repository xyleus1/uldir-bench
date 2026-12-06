"""Run two fresh frozen-policy races to measure the effect of shared evidence."""

import json
import os
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

from .race import SEATS
from .race_report import race_report
from .realm_bridge import load_realms


def _check_allocations(manifests, guild_count):
    snapshots, journals, seats = set(), set(), set()
    for manifest in manifests:
        for bridge in load_realms(manifest, guild_count).values():
            snapshots.add(bridge.opening_snapshot)
            stat = bridge.log.stat()
            journal = (stat.st_dev, stat.st_ino)
            bindings = {(player.endpoint, player.character) for player in bridge.players}
            if journal in journals or seats.intersection(bindings):
                raise ValueError("benchmark arms need distinct realm journals and player endpoints")
            journals.add(journal)
            seats.update(bindings)
            if bridge.lease_path.exists():
                raise ValueError(f"benchmark realm is already reserved or used: {bridge.log}")
            with bridge.log.open("rb") as stream:
                bridge.check_fresh_log(stream)
    if len(snapshots) != 1:
        raise ValueError("benchmark manifests must share the same opening snapshot")


def _compare(forum, private):
    controls = []
    for report, arm in ((forum, "forum"), (private, "private")):
        capped = (report["status"] == "censored" and report["reason"] == "time_cap"
                  and report["elapsed_seconds"] == report["time_cap_seconds"])
        if not report["event_log_present"] or not (report["verified_clear"] or capped):
            raise ValueError(f"the {arm} arm needs a clear or a completed time-cap observation")
        settings = dict(report["controls"] or {})
        if settings.pop("arm", None) != arm or report["arm"] != arm:
            raise ValueError(f"unexpected archive condition in the {arm} arm")
        if (report["policy"] or {}).get("mode") != "frozen":
            raise ValueError(f"the {arm} arm needs verified frozen-policy traces from every seat")
        controls.append(settings)
    if forum["race_id"] == private["race_id"]:
        raise ValueError("benchmark arms must be independent race histories")
    if controls[0] != controls[1]:
        raise ValueError("benchmark arms have different run settings")
    for key in ("scale", "opening_snapshot", "references", "policy"):
        if not forum[key] or forum[key] != private[key]:
            raise ValueError(f"benchmark arms have missing or different {key}")


def benchmark(scale, *, guild_count, difficulty, time_cap_seconds, forum_realms, no_forum_realms, directory, dry_run):
    """Resolve or run a matched pair using the ordinary frozen race entry point."""
    directory = (directory or Path("outputs/benchmarks") / uuid4().hex).expanduser().resolve()
    manifests = {"forum": forum_realms.expanduser().resolve(), "no_forum": no_forum_realms.expanduser().resolve()}
    plan = {"scale": scale, "difficulty": difficulty, "guilds": guild_count, "agents": guild_count * SEATS,
            "time_cap_seconds": time_cap_seconds, "directory": str(directory),
            "manifests": {arm: str(path) for arm, path in manifests.items()}}
    if dry_run:
        return {**plan, "dry_run": True}

    _check_allocations(manifests.values(), guild_count)
    directory.mkdir(parents=True)
    env = os.environ.copy()
    env.pop("VF_RUN_ID", None)
    results = {}
    for arm, manifest in manifests.items():
        run_dir = directory / arm
        args = [sys.executable, "-m", "uldir", "run", "--scale", scale, "--agents", str(guild_count * SEATS),
                "--difficulty", difficulty, "--time-cap", str(time_cap_seconds), "--realms", str(manifest),
                "--output-dir", str(run_dir), "--forum", "on" if arm == "forum" else "off"]
        outcome = subprocess.run(args, env=env, stdout=sys.stderr)
        if outcome.returncode:
            raise RuntimeError(f"{arm} race exited with code {outcome.returncode}. Artifacts are in {directory}")
        receipts = list((run_dir / "races").glob("*/result.json"))
        if len(receipts) != 1:
            raise RuntimeError(f"expected one completed race receipt in {run_dir}")
        results[arm] = {**race_report(receipts[0].parent), "directory": str(receipts[0].parent)}

    try:
        _compare(results["forum"], results["no_forum"])
    except ValueError as exc:
        raise ValueError(f"{exc}. Artifacts are in {directory}") from exc
    comparison = {**plan, **results}
    with (directory / "comparison.json").open("x", encoding="utf-8") as out:
        json.dump(comparison, out, indent=2, allow_nan=False)
    return comparison
