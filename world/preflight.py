"""Check the private inputs HavenCore needs before importing a realm."""

import argparse
from pathlib import Path


DATABASES = ("bfa_auth", "bfa_characters", "bfa_hotfixes", "bfa_world")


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
    for pattern in ("dbc/**/Map.db2", "maps/1861_*.map", "vmaps/1861.vmtree",
                    "mmaps/1861.mmap", "mmaps/1861*.mmtile"):
        if not any(path.is_file() and path.stat().st_size for path in data.glob(pattern)):
            missing.append(f"Missing extracted build 35662 data: {data / pattern}")
    return missing


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("private", type=Path, help="Directory containing sql/ and client-data/")
    errors = problems(parser.parse_args().private)
    if errors:
        parser.exit(1, "\n".join(errors) + "\n")
    print("Found the expected dump names and map 1861 samples. Validate the imported realm in game.")
