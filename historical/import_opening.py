"""Rebuild Method's opening Taloc evidence from Raider.IO's public boss-kill API."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlencode
from urllib.request import Request, urlopen


OUTPUT = Path(__file__).with_name("opening.jsonl")
FRAME = "https://i.ytimg.com/vi/5J9Ne0pZ-eI/maxres2.jpg"
VIDEO = "https://www.youtube.com/watch?v=5J9Ne0pZ-eI"
CUTOFF = datetime(2018, 9, 12, tzinfo=timezone.utc)
BOSSES = (
    "taloc", "mother", "zekvoz-herald-of-nzoth", "vectis", "fetid-devourer",
    "zul-reborn", "mythrax-the-unraveler", "ghuun",
)
REPORTS = [(mode, boss) for mode in ("mythic", "heroic", "normal") for boss in BOSSES]
OPENING = ("mythic", "taloc")
GINGI_LINK = ("mythic", "mother")
GINGI = 9205267

# Row-major order in the published video frame. IDs resolve nicknames and truncated names.
SEATS = (
    124367, 124432, 17669814, 18917354, GINGI,
    17674645, 16897134, 8901927, 124465, 8970563,
    124266, 7261250, 124477, 124319, 124425,
    3945283, 8076034, 124306, 9762275, 124293,
)


def report_url(key):
    mode, boss = key
    query = urlencode(dict(region="eu", realm="tarren-mill", guild="Method",
                           raid="uldir", difficulty=mode, boss=boss))
    return "https://raider.io/api/v1/guilds/boss-kill?" + query


def fetch(key):
    request = Request(report_url(key), headers={"User-Agent": "Uldir-Bench historical importer"})
    with urlopen(request, timeout=30) as response:
        return json.load(response)


def timestamp(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def build(reports):
    opening = reports[OPENING]
    characters = {row["character"]["id"]: row["character"] for row in opening["roster"]}
    if set(characters) != set(SEATS) - {GINGI}:
        raise ValueError("The opening roster has changed. Reconcile it with the Taloc film.")
    characters[GINGI] = next(row["character"] for row in reports[GINGI_LINK]["roster"]
                            if row["character"]["id"] == GINGI)
    candidates = {cid: [] for cid in SEATS}
    for key, report in reports.items():
        for row in report["roster"]:
            character = row["character"]
            gear = character.get("items")
            cid = character["id"]
            if cid not in candidates or not gear:
                continue
            created_at = timestamp(gear["created_at"])
            if created_at < CUTOFF:
                candidates[cid].append((created_at, key, gear))

    def observation_rank(observation):
        created_at, report_key, _ = observation
        defeated_at = timestamp(reports[report_key]["kill"]["defeatedAt"])
        # On a tie, prefer the opening report, then the earliest kill.
        return created_at, report_key == OPENING, -defeated_at.timestamp(), report_key

    records = [{"type": "scope", "video": VIDEO, "frame": FRAME,
                "opening_report": report_url(OPENING),
                "raider_io_defeated_at": opening["kill"]["defeatedAt"],
                "raider_io_average_equipped_ilvl": opening["kill"]["itemLevelEquippedAvg"],
                "equipment_cutoff_exclusive_utc": CUTOFF.isoformat()}]
    for number, cid in enumerate(SEATS, 1):
        character = characters[cid]
        inferred_identity = cid == GINGI
        source = GINGI_LINK if inferred_identity else OPENING
        seat = {"type": "seat", "seat": number, "character_id": cid,
                "name": character["name"].removesuffix(f"-{cid}"),
                "class": character["class"]["name"], "roster_source": report_url(source),
                "identity": "inferred_from_hunter_hud_and_mother" if inferred_identity else "opening_roster",
                "equipment_observation": None}
        records.append(seat)
        if not candidates[cid]:
            continue
        _, key, gear = max(candidates[cid], key=observation_rank)
        seat["equipment_observation"] = {
            "source": report_url(key), "created_at": gear["created_at"],
            "item_level_equipped": gear["item_level_equipped"],
            "item_level_total": gear["item_level_total"], "artifact_traits": gear["artifact_traits"],
        }
        for slot, item in sorted(gear["items"].items()):
            if slot in {"shirt", "tabard"}:
                continue
            record = {"type": "item", "seat": number, "slot": slot}
            for field in ("item_id", "item_level", "name", "bonuses", "gems", "enchant",
                          "enchants", "heart_of_azeroth"):
                if field in item:
                    record[field] = item[field]
            record["azerite_powers"] = [
                {"id": power["id"], "tier": power["tier"], "spell_id": power["spell"]["id"]}
                for power in item["azerite_powers"]
            ]
            records.append(record)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare freshly downloaded evidence with Git")
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=4) as pool:
        reports = dict(zip(REPORTS, pool.map(fetch, REPORTS)))
    records = build(reports)
    content = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records)
    if args.check:
        if OUTPUT.read_text(encoding="utf-8") != content:
            raise SystemExit("Raider.IO evidence has changed. Review the regenerated manifest.")
    else:
        with NamedTemporaryFile("w", encoding="utf-8", newline="\n", dir=OUTPUT.parent,
                                delete=False) as temporary:
            temporary.write(content)
        Path(temporary.name).replace(OUTPUT)
    seats = [r for r in records if r["type"] == "seat"]
    observed = sum(r["equipment_observation"] is not None for r in seats)
    print(f"{len(seats)} seats, {observed} dated sets, {len(records) - len(seats) - 1} occupied combat slots")


if __name__ == "__main__":
    main()
