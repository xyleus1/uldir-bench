"""Check the private inputs HavenCore needs before importing a realm."""

import argparse
from pathlib import Path


DATABASES = ("bfa_auth", "bfa_characters", "bfa_hotfixes", "bfa_world")
RACE_MAPS = (1642, 1861)  # Zandalar outside the portal, then Uldir.


def problems(root: Path) -> list[str]:
    missing = []
    sql = root / "sql"
    expected = {name + ".sql" for name in DATABASES}
    for name in sorted(expected):
        path = sql / name
        if not path.is_file() or not path.stat().st_size:
            missing.append(f"Missing or empty SQL dump: {path}")
    for path in sorted(sql.glob("*.sql")):
        if path.name not in expected:
            missing.append(f"Move unrelated dump out of the upstream import directory: {path}")

    data = root / "client-data"
    patterns = ["dbc/**/Map.db2"]
    for map_id in RACE_MAPS:
        patterns.extend((f"maps/{map_id}_*.map", f"vmaps/{map_id}.vmtree",
                         f"vmaps/{map_id}_*.vmtile", f"mmaps/{map_id}.mmap",
                         f"mmaps/{map_id}*.mmtile"))
    for pattern in patterns:
        if not any(path.is_file() and path.stat().st_size for path in data.glob(pattern)):
            missing.append(f"Missing extracted build 35662 data: {data / pattern}")
    return missing


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("private", type=Path, help="Directory containing sql/ and client-data/")
    errors = problems(parser.parse_args().private)
    if errors:
        parser.exit(1, "\n".join(errors) + "\n")
    print("Found the expected dumps and terrain samples for Zandalar (1642) and Uldir (1861). "
          "Verify the portal crossing on the imported realm.")
