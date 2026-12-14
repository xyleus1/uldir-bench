"""Identity of the private Circle client used by the Uldir benchmark."""

import csv
import hashlib
import re


BUILD = 35662
VERSION = f"8.3.7.{BUILD}"
CIRCLE_SHA256 = "dd71efe012c5832e358942a421e4d8721790fab2b4ba82d0085e6a961be761ee"


def verified_executable(source):
    """Use the same build, executable selection, and CASC checks on host and seat."""
    info = source / ".build.info"
    if not info.is_file():
        raise ValueError(f"{source} must contain .build.info for build {VERSION}")
    with info.open(encoding="utf-8-sig") as stream:
        table = csv.reader(stream, delimiter="|")
        columns = [key.split("!")[0] for key in next(table, [])]
        records = [dict(zip(columns, row)) for row in table]
    active = [row for row in records if row.get("Version") == VERSION and row.get("Active") == "1"
              and row.get("Product", "wow") == "wow"]
    if not active:
        raise ValueError(f"expected an active WoW {VERSION} record in .build.info")

    exe = source / "_retail_" / "Wow.exe"
    if not exe.is_file():
        exe = source / "Wow.exe"
    if not exe.is_file():
        raise ValueError("missing the approved WoW Circle Wow.exe")
    with exe.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != CIRCLE_SHA256:
            raise ValueError("Wow.exe does not match the approved WoW Circle SHA-256")

    data = source / "Data"
    if not (data / "data" / "data.000").is_file():
        raise ValueError(f"{source} is missing the private CASC data archive")
    keys = [row["Build Key"] for row in active if row.get("Build Key")]
    if keys and not any(re.fullmatch(r"[a-f0-9]{32}", key)
                        and (data / "config" / key[:2] / key[2:4] / key).is_file() for key in keys):
        raise ValueError("the active build key is missing from the private CASC data")
    return exe
