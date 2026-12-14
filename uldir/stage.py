"""Stage private HavenCore templates and independent, persistent raid projects on Linux."""

import hashlib
import json
import math
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager

from bfa_player.client import BUILD, CIRCLE_SHA256, verified_executable
from uldir.race import resolve_guild_count
from world.preflight import DATABASES, problems

REPO = Path(__file__).resolve().parents[1]
WORLD = REPO / "world"
RPC_BASE = 8800
# Class, Horde race and specialization for seats on Method's opening Taloc roster.
# The historical roster records classes. Specializations below are deployment assumptions.
SEATS = [(10, 2, 268), (10, 2, 268), (8, 8, 64), (12, 10, 577),
         (3, 8, 253), (3, 8, 253), (1, 2, 71), (9, 2, 265),
         (2, 10, 70), (8, 8, 64), (8, 8, 64), (9, 2, 265),
         (11, 8, 102), (6, 2, 252), (1, 2, 71), (5, 8, 256),
         (8, 8, 64), (11, 8, 105), (2, 10, 65), (10, 2, 270)]
SLOTS = ["head", "neck", "shoulder", "shirt", "chest", "waist", "legs", "feet", "wrist",
         "hands", "finger1", "finger2", "trinket1", "trinket2", "back", "mainhand", "offhand"]
# Plate physical raiders use the observed ret paladin kit. Leather druids and Mistweaver
# use leather armor and an intellect staff. Holy gets plate armor and a healer's weapon.
DONORS = {7: (9, 9), 13: (1, 17), 14: (9, 9), 15: (9, 9),
          18: (1, 17), 19: (9, 16), 20: (1, 17)}


def _run(args, **kwargs):
    return subprocess.run(list(map(str, args)), check=True, **kwargs)


def _out(args, **kwargs):
    return _run(args, stdout=subprocess.PIPE, **kwargs).stdout.decode("utf-8").strip()


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
        name = stream.name
    os.replace(name, path)


def _json(path, value):
    _write(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _recipe():
    paths = ["world/stage_players.cpp", "world/prepare.sh", "world/staging.patch", "world/extract.sh",
             "world/havencore.patch", "world/database.py", "world/sockets.sql", "world/compose.yml",
             "world/preflight.py", "historical/opening.jsonl", "bfa_player/client.py", "uldir/stage.py"]
    return hashlib.sha256("".join(_digest(REPO / path) for path in paths).encode()).hexdigest()


def client_path(root, source):
    if source.startswith("s3://"):
        directory = root / "client"
        marker = root / "client-source.json"
        if marker.exists() and _read(marker) != source:
            raise ValueError("a different client S3 prefix already owns this fixture")
        if not marker.exists() and directory.exists() and any(directory.iterdir()):
            raise ValueError("select ULDIR_CLIENT as a local path to use the existing client directory")
        _json(marker, source)
        _run(["aws", "s3", "sync", source, directory, "--only-show-errors"])
    else:
        directory = Path(source).expanduser().resolve()
    if directory.name == "_retail_" and (directory.parent / ".build.info").is_file():
        directory = directory.parent
    verified_executable(directory)
    return directory


def _assets(root, client, core):
    if not any("extracted" in reason for reason in problems(root)):
        return
    target = root / "client-data"
    attempt = root / "build" / "extracting"
    output = attempt / "client-data"
    build = root / "build" / "extractor-cache"
    output.mkdir(parents=True, exist_ok=True)
    build.mkdir(exist_ok=True)
    tag = "uldir-haven-toolchain:4f48340"
    _run(["docker", "build", "-t", tag, "-f", core / "docker/Dockerfile.dev-builder", core])
    _run(["docker", "run", "--rm", "--user", f"{os.getuid()}:{os.getgid()}", "-e",
          "BUILD_JOBS=" + os.environ.get("BUILD_JOBS", "2"), "-v", f"{core}:/src:ro",
          "-v", f"{build}:/build", "-v", f"{client}:/client:ro", "-v", f"{output}:/output",
          "-v", f"{WORLD / 'extract.sh'}:/extract.sh:ro", tag, "sh", "/extract.sh"])
    faults = [issue for issue in problems(attempt) if "extracted" in issue]
    if faults:
        raise RuntimeError("\n".join(faults))
    if target.exists():
        target.rename(root / "build" / ("incomplete-client-data-" + secrets.token_hex(6)))
    output.rename(target)


def _roster():
    rows = [json.loads(line) for line in (REPO / "historical/opening.jsonl").read_text(encoding="utf-8").splitlines()]
    items = {r["seat"]: [] for r in rows if r["type"] == "seat"}
    for record in rows:
        if record["type"] == "item":
            items[record["seat"]].append(record)
    roster, native = [], []
    for row in (r for r in rows if r["type"] == "seat"):
        n = row["seat"]
        armor, weapon = DONORS.get(n, (n, n))
        gear = [item for item in items[armor] if item["slot"] not in ("mainhand", "offhand")]
        gear += [item for item in items[weapon] if item["slot"] in ("mainhand", "offhand")]
        # Off-hand frill from the priest's observed weapon set is not equippable by Holy Paladins.
        if n == 19:
            gear = [item for item in gear if item["slot"] != "offhand"]
        if not gear or not any(item["slot"] == "mainhand" for item in gear):
            raise ValueError(f"incomplete playable opening gear for {row['name']}")
        cls, race, spec = SEATS[n - 1]
        account = f"seat{n:02}@uldir.invalid"
        password = secrets.token_hex(8)
        native.append(f"{row['name']} {account} {password} {cls} {race} {spec} {len(gear)}")
        for item in gear:
            powers = [p["id"] for p in item["azerite_powers"] if p["tier"] != 999]
            gems = item["gems"]
            native.append(" ".join(map(str, [SLOTS.index(item["slot"]), item["item_id"],
                len(item["bonuses"]), *item["bonuses"], len(gems), *gems,
                item.get("enchant", 0), len(powers), *powers])))
        roster.append({"character": row["name"], "account": account, "password": password, "spec": spec,
                       "armor_source_seat": armor, "weapon_source_seat": weapon})
    if len(roster) != 20:
        raise ValueError("expected twenty Method roster entries")
    return roster, "\n".join(native) + "\n"


def _overlay(folder, client, roster, template=False):
    world = {"volumes": [f"{folder / 'logs'}:/opt/bfacore/bin/Logs"]}
    services = {"worldserver": world}
    if template:
        world["volumes"].append(f"{folder / 'native'}:/opening")
        world["environment"] = {"ULDIR_PREPARE_OPENING": "1"}
        world["restart"] = "no"
    else:
        world["ports"] = [f"127.0.0.1::{RPC_BASE+i}" for i in range(len(roster))]
        for i, char in enumerate(roster):
            services[f"player-{i+1}"] = {
                "image": "uldir-bfa-player:local", "network_mode": "service:worldserver",
                "user": f"{os.getuid()}:{os.getgid()}" if os.getuid() else "1000:1000",
                "depends_on": ["bnetserver"], "restart": "unless-stopped",
                "environment": {"BFA_REALM": "127.0.0.1", "RPC_PORT": str(RPC_BASE+i),
                                "ULDIR_LOGIN_FILE": "/seat/login.json", "DISPLAY": f":{42+i}"},
                # Wine's CASC opens need write access to the host's working Data copy.
                # Keep the executable and each seat's game settings on separate mounts.
                "volumes": [f"{client}:/client:ro", f"{folder / 'seats' / str(i+1)}:/seat",
                            f"{client / 'Data'}:/client/Data:rw"],
            }
    # The default single-host Docker address pools can run out before the 100th guild.
    return {"services": services, "networks": {"default": {"ipam": {"config": [{"subnet": (folder / "subnet").read_text().strip()}]}}}}


def _new_subnet(root):
    from ipaddress import ip_network
    network_ids = _out(["docker", "network", "ls", "-q"]).splitlines()
    used = []
    if network_ids:
        for network in json.loads(_out(["docker", "network", "inspect", *network_ids])):
            used += [ip_network(c["Subnet"]) for c in network["IPAM"].get("Config") or [] if c.get("Subnet")]
    used += [ip_network(path.read_text().strip()) for path in (root / "projects").glob("*/subnet")]
    pool = ip_network(os.environ.get("ULDIR_NETWORK_POOL", "198.18.0.0/15"))
    if pool.version != 4 or pool.prefixlen > 28:
        raise ValueError("ULDIR_NETWORK_POOL must be an IPv4 range at least /28")
    for candidate in pool.subnets(new_prefix=28):
        if all(not candidate.overlaps(network) for network in used if network.version == 4):
            return str(candidate)
    raise ValueError("no free /28 in ULDIR_NETWORK_POOL")


class Project:
    def __init__(self, root, core, folder, env):
        self.root, self.core, self.folder, self.env = root, core, folder, env
        self.name = folder.name
        self.compose = ["docker", "compose", "-p", self.name, "-f", str(core / "docker-compose.yml"),
                        "-f", str(WORLD / "compose.yml"), "-f", str(folder / "services.json")]
        # Use an env file for Compose variable resolution by the DB migration subprocess.
        self.compose += ["--env-file", str(root / "compose.env")]
        self.mysql = self.compose + ["exec", "-T", "mysql", "sh", "-c",
            'export MYSQL_PWD="$MYSQL_ROOT_PASSWORD"; exec mysql -uroot --default-character-set=utf8mb4 --batch --skip-column-names "$@"',
            "uldir-db"]

    def run(self, *args, **kwargs):
        return _run(self.compose + list(args), env=self.env, **kwargs)

    def sql(self, statement):
        return _out(self.mysql, input=statement.encode(), env=self.env)

    def start_db(self):
        self.run("up", "--no-build", "--no-recreate", "--wait", "--wait-timeout", "180", "mysql")

    def import_sql(self, folder):
        self.start_db()
        existing = self.sql("SELECT COUNT(*) FROM information_schema.tables WHERE table_schema IN "
                            "('bfa_auth','bfa_world','bfa_characters','bfa_hotfixes');")
        if existing != "0":
            raise RuntimeError(f"refusing to import SQL over populated realm {self.name}")
        for db in DATABASES:
            with (folder / f"{db}.sql").open("rb") as sql:
                _run(self.mysql + [db], stdin=sql, env=self.env, stdout=subprocess.DEVNULL)

    def dump(self, dest):
        dest.mkdir()
        for db in DATABASES:
            with (dest / f"{db}.sql").open("xb") as out:
                self.run("exec", "-T", "mysql", "sh", "-c",
                         'export MYSQL_PWD="$MYSQL_ROOT_PASSWORD"; exec mysqldump -uroot --single-transaction '
                         '--skip-dump-date --hex-blob --no-tablespaces --set-gtid-purged=OFF --routines --triggers "$@"',
                         "uldir-dump", db, stdout=out)


def _allocation(root, core, client, lease, env, roster, template=False):
    # Only a completed DB import or an already-running world may be resumed.
    # A crashed import gets a new private project; the possibly partial DB stays intact.
    if lease.exists():
        state = _read(lease)
        folder = root / "projects" / state["name"]
        if state["phase"] == "prepared":
            if not folder.is_dir():
                raise RuntimeError(f"missing project for {lease}")
            found = subprocess.run(["docker", "volume", "inspect", f"{folder.name}_mysql_data"],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if found.returncode:
                raise RuntimeError(f"realm volume for {folder.name} is absent; cannot resume its lockout")
            return Project(root, core, folder, env), False
        if state["phase"] != "importing":
            raise RuntimeError(f"unknown allocation state in {lease}")
        # No game clients launch before "prepared" is durable. Release the resources
        # of a failed template/import while retaining its DB and logs for diagnosis.
        abandoned = Project(root, core, folder, env)
        abandoned.run("stop")
    folder = root / "projects" / ("uldir-" + secrets.token_hex(8))
    folder.mkdir(parents=True, mode=0o700)
    (folder / "logs").mkdir()
    _write(folder / "subnet", _new_subnet(root))
    if template:
        (folder / "native").mkdir()
    _json(folder / "services.json", _overlay(folder, client, roster, template))
    _json(lease, {"name": folder.name, "phase": "importing"})
    return Project(root, core, folder, env), True


def _wait_for_opening(project, timeout=900):
    native = project.folder / "native"
    receipt, failure = native / "receipt", native / "failure"

    def ready():
        if failure.is_file():
            raise RuntimeError(f"{native}: {failure.read_text().strip()}")
        return receipt.is_file()

    until = time.monotonic() + timeout
    while time.monotonic() < until:
        if ready():
            return
        listing = project.run("ps", "--all", "--format", "json", "worldserver",
                              stdout=subprocess.PIPE, text=True, timeout=15).stdout.strip()
        try:
            containers = json.loads(listing or "[]")
        except json.JSONDecodeError:
            # Some Compose versions print one JSON object per line.
            containers = [json.loads(line) for line in listing.splitlines() if line.strip()]
        if isinstance(containers, dict):
            containers = [containers]
        for container in containers:
            if container.get("Service") == "worldserver" and container.get("State") in ("exited", "dead"):
                if ready():
                    return
                code = container.get("ExitCode", "unavailable")
                name = container.get("Name", "worldserver")
                raise RuntimeError(f"{project.name}: native opening {name} exited with code {code} before {receipt}. "
                                   f"See {project.folder / 'logs'} and Docker logs for {name}.")
        time.sleep(2)
    raise TimeoutError(f"realm did not produce {receipt}; inspect its Compose logs")


def _taloc(project):
    """The release puts a local passenger offset in an ordinary map spawn. Split its Mythic row."""
    source = 210456400
    raw = project.sql("USE bfa_world; SELECT c.guid,c.spawnDifficulties,c.position_x,c.position_y,c.position_z,c.orientation,"
        "g.position_x,g.position_y,g.position_z,g.orientation,s.LocX,s.LocY,s.LocZ,s.Facing,"
        "t.displayId,t.Data0,t.Data1,t.Data6 "
        "FROM creature c JOIN gameobject g ON g.id=287464 AND g.map=c.map "
        "JOIN gameobject_template t ON t.entry=g.id AND t.type=11 "
        "JOIN world_safe_locs s ON s.ID=6552 AND s.MapID=c.map "
        "WHERE c.id=137119 AND c.map=1861 AND FIND_IN_SET('16',c.spawnDifficulties) "
        "AND g.guid=210414376 AND NOT EXISTS(SELECT 1 FROM transports WHERE entry=g.id);")
    fields = raw.split("\t")
    if len(fields) != 18 or fields[:2] != [str(source), "14,15,16,17"]:
        raise ValueError("unexpected Taloc spawn, elevator or entrance")
    if fields[14:] != ["49103", "90000", "0", "0"]:
        raise ValueError("Taloc elevator differs from the verified build animation")
    dx,dy,dz,do,ex,ey,ez,eo,sx,sy,sz,sd = map(float, fields[2:14])
    observed = (dx,dy,dz,do,ex,ey,ez,eo,sx,sy,sz,sd)
    pinned = (-17.5101,.185685,.136842,6.28056,-269.164,-256.042,1120.57,3.22886,
              -349.704,-255.621,1120.95,357.276)
    if not all(math.isclose(a,b,abs_tol=.005,rel_tol=0) for a,b in zip(observed,pinned)):
        raise ValueError("Taloc geometry differs from the pinned release")
    # Creature::LoadFromDB consumes absolute world coordinates. Static passenger loading
    # uses type-15 moTransport.SpawnMap. The Taloc platform is a type-11 gameobject.
    # Project its stored offset with TransportBase::CalculatePassengerPosition.
    x = ex + dx*math.cos(eo) - dy*math.sin(eo)
    y = ey + dx*math.sin(eo) + dy*math.cos(eo)
    z, orientation = ez+dz, (eo+do) % math.tau
    deps = project.sql(f"""USE bfa_world; SELECT
        (SELECT COUNT(*) FROM creature_addon WHERE guid={source}),
        (SELECT COUNT(*) FROM spawn_group WHERE spawnType=0 AND spawnId={source}),
        (SELECT COUNT(*) FROM linked_respawn WHERE guid={source} OR linkedGuid={source}),
        (SELECT COUNT(*) FROM creature_formations WHERE leaderGUID={source} OR memberGUID={source}),
        (SELECT COUNT(*) FROM conditions WHERE SourceEntry IN(-{source},{source}) OR ConditionValue1={source}
          OR ConditionValue2={source});""")
    if deps != "1\t0\t0\t0\t0":
        raise ValueError("unexpected Taloc spawn dependencies")
    # The world loader consumes radians. The build-35662 transport animation is
    # at the upper floor at 90,500 ms, which is the second stop-frame slot.
    bearing = math.radians(sd)
    clone = project.sql(f"""USE bfa_world;
        CREATE TEMPORARY TABLE mythic_taloc LIKE creature;
        CREATE TEMPORARY TABLE mythic_taloc_addon LIKE creature_addon;
        START TRANSACTION;
        SET @new=(SELECT MAX(guid)+1 FROM creature);
        INSERT INTO mythic_taloc SELECT * FROM creature WHERE guid={source};
        INSERT INTO mythic_taloc_addon SELECT * FROM creature_addon WHERE guid={source};
        UPDATE mythic_taloc SET guid=@new,spawnDifficulties='16',position_x={x},position_y={y},
          position_z={z},orientation={orientation};
        UPDATE mythic_taloc_addon SET guid=@new;
        UPDATE creature SET spawnDifficulties='14,15,17' WHERE guid={source};
        INSERT INTO creature SELECT * FROM mythic_taloc;
        INSERT INTO creature_addon SELECT * FROM mythic_taloc_addon;
        UPDATE world_safe_locs SET Facing={bearing} WHERE ID=6552 AND MapID=1861;
        UPDATE gameobject_template SET Data1=2,Data6=90500 WHERE entry=287464 AND type=11;
        COMMIT;
        SELECT guid FROM creature WHERE id=137119 AND map=1861 AND FIND_IN_SET('16',spawnDifficulties);""")
    if not clone.isdecimal() or int(clone) == source:
        raise RuntimeError("failed to isolate the Mythic Taloc spawn")
    # The first two passage doors start open. At the default seven yards/second,
    # follow the entrance bearing until the ordinary target/approach SDK can take over.
    along = (x-sx)*math.cos(bearing) + (y-sy)*math.sin(bearing)
    across = abs((x-sx)*math.sin(bearing) - (y-sy)*math.cos(bearing))
    if not 90 < along < 105 or across > 8 or abs(z-sz) > 2:
        raise ValueError("opening corridor geometry requires a different approach")
    seconds = (along - 40) / 7
    route = [{"action":"forward","seconds":3.0}] * int(seconds//3)
    if seconds % 3:
        route.append({"action":"forward","seconds":round(seconds % 3, 3)})
    return {"source_guid":source, "mythic_guid":int(clone), "local_offset":[dx,dy,dz,do],
            "elevator":[ex,ey,ez,eo], "world_position":[x,y,z,orientation],
            "entry_position":[sx,sy,sz], "entry_bearing_deg":sd, "elevator_start_stop_ms":90500, "route":route}



def _seed_db(project, root, roster, template):
    from world.database import apply_updates
    project.import_sql(root / "sql")
    apply_updates(project.core, project.mysql)
    # The release contains two overlapping exterior/interior portal pairs. Keep the
    # pair that actually transfers between maps. Verify identities before changing this template.
    portals = project.sql("SELECT a.guid,a.map_id,t.PortLocID FROM bfa_world.areatrigger a "
        "JOIN bfa_world.areatrigger_teleport t ON t.ID=-CAST(a.guid AS SIGNED) "
        "WHERE a.guid IN (101,102,111,112) ORDER BY a.guid")
    if portals.splitlines() != ["101\t1861\t6552", "102\t1642\t6551", "111\t1642\t6552", "112\t1861\t6551"]:
        raise RuntimeError("Uldir entrance spawn set differs from verified Databases2")
    project.sql("DELETE FROM bfa_world.areatrigger WHERE guid IN (101,102);")
    taloc = _taloc(project)
    project.run("up", "-d", "--no-recreate", "--no-build", "worldserver")
    native = project.folder / "native"
    _wait_for_opening(project)
    project.run("stop", "-t", "90", "worldserver")
    lines = (native / "receipt").read_text(encoding="utf-8").splitlines()
    x, y, z, facing = map(float, lines[0].split())
    if not all(map(math.isfinite, (x, y, z, facing))) or len(lines) != 21:
        raise ValueError("invalid native player receipt")
    rows = [line.split() for line in lines[1:]]
    if [r[2] for r in rows] != [r["character"] for r in roster]:
        raise ValueError("opening roster does not match native characters")
    ids = [int(r[0]) for r in rows]
    chars = ",".join(map(str, ids))
    leader = ids[0]
    members = ",".join(f"(1,{guid},0,{i//5},0)" for i, guid in enumerate(ids))
    # Fresh public base only. The race never updates character positions through SQL.
    project.sql(f"""USE bfa_characters;
        START TRANSACTION;
        UPDATE characters SET map=1642, instance_id=0,position_x={x},position_y={y},position_z={z},
            orientation={facing} WHERE guid IN ({chars});
        INSERT INTO bfa_characters.groups (guid,leaderGuid,lootMethod,looterGuid,lootThreshold,icon1,icon2,icon3,icon4,icon5,
            icon6,icon7,icon8,groupType,difficulty,raidDifficulty,legacyRaidDifficulty,masterLooterGuid)
            VALUES (1,{leader},1,0,2,0,0,0,0,0,0,0,0,2,1,16,3,0);
        INSERT INTO group_member (guid,memberGuid,memberFlags,subgroup,roles) VALUES {members};
        UPDATE bfa_auth.realmcharacters SET numchars=1 WHERE acctid IN (SELECT account FROM characters);
        UPDATE bfa_auth.account SET expansion=7 WHERE id IN (SELECT account FROM characters);
        COMMIT;""")
    verify = project.sql("SELECT COUNT(*) FROM bfa_characters.characters c JOIN bfa_characters.group_member g "
        "ON c.guid=g.memberGuid JOIN bfa_auth.account a ON c.account=a.id WHERE c.map=1642 AND c.level=120 "
        "AND a.expansion=7 AND g.guid=1 AND 1=(SELECT COUNT(*) FROM bfa_characters.characters sibling "
        "WHERE sibling.account=c.account) AND NOT EXISTS(SELECT 1 FROM bfa_auth.account_access e "
        "WHERE e.id=c.account AND e.gmlevel>0) AND EXISTS (SELECT 1 FROM bfa_characters.character_inventory i "
        "WHERE i.guid=c.guid AND i.bag=0 AND i.slot=15) AND EXISTS "
        "(SELECT 1 FROM bfa_characters.character_spell s WHERE s.guid=c.guid AND s.active=1)")
    if verify != "20":
        raise RuntimeError(f"only {verify}/20 ordinary raid members with spells and main hands at entrance")
    template.mkdir(exist_ok=True)
    sql = project.folder / "opening-sql"
    project.dump(sql)
    files = {db: _digest(sql / f"{db}.sql") for db in DATABASES}
    digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    _json(template / "template.json", {"opening_snapshot": digest, "databases": files, "sql": str(sql),
          "documents": str(native), "taloc": taloc,
          "recipe": _recipe(), "entrance": {"x": x, "y": y, "radius": 8}, "roster": roster})
    project.run("stop", "mysql")


def _identity(players, guild, snapshot, fresh, timeout, client_sha256=None):
    from concurrent.futures import ThreadPoolExecutor
    from urllib.error import URLError
    from wow import Player, RPCError
    deadline = time.monotonic() + timeout

    def check(row):
        api = Player(row["character"], row["rpc_url"])
        expected = {"character": api.character, "guild": guild, "opening_snapshot": snapshot, "build": BUILD,
                    "account_security": 0, "in_world": True}
        if client_sha256:
            expected["client_sha256"] = client_sha256
        if fresh:
            expected.update(map=1642, at_entrance=True, difficulty=16)
        last = "waiting for an ordinary character to enter the world"
        while time.monotonic() < deadline:
            try:
                seen = api._call("race.identity", {}, timeout=5)
                if (isinstance(seen, dict) and all(type(seen.get(k)) is type(v) and seen[k] == v
                                                   for k, v in expected.items())
                        and isinstance(seen.get("guid"), str) and seen["guid"]
                        and isinstance(seen.get("session_id"), str) and seen["session_id"]):
                    receipt = {k: seen[k] for k in ("character", "guid", "map", "difficulty", "session_id")}
                    if client_sha256:
                        receipt["client_sha256"] = seen["client_sha256"]
                    return receipt
                if client_sha256 and isinstance(seen, dict) and seen.get("client_sha256") != client_sha256:
                    raise ValueError(f"{guild}/{api.character}: live client did not attest the approved Circle SHA-256")
                last = "live identity or location differs from staged character"
            except (RPCError, URLError, ConnectionError, TimeoutError, OSError) as error:
                last = type(error).__name__
            time.sleep(2)
        raise TimeoutError(f"{guild}/{api.character}: {last}; inspect its seat and worldserver logs")
    with ThreadPoolExecutor(max_workers=len(players)) as pool:
        receipts = list(pool.map(check, players))
    if len({row["guid"] for row in receipts}) != len(players):
        raise RuntimeError(f"{guild} has duplicate live character GUIDs")
    return receipts


def _deploy_guild(root, core, client, fixture, group_dir, guild, smoke, env):
    lease = group_dir / (guild + ".lease")
    roster = fixture["roster"][:1] if smoke else fixture["roster"]
    project, new = _allocation(root, core, client, lease, env, roster)
    folder = project.folder
    if new:
        project.import_sql(Path(fixture["sql"]))
        for i, row in enumerate(roster):
            seat = folder / "seats" / str(i+1)
            seat.mkdir(parents=True, mode=0o700)
            login = {k: row[k] for k in ("account", "password", "character")}
            _json(seat / "login.json", {**login, "sole_character": True})
            _json(seat / "seat.json", {"character": row["character"], "guild": guild,
                  "opening_snapshot": fixture["opening_snapshot"], "account_security": 0, "entrance": fixture["entrance"]})
            if os.getuid() == 0:
                for entry in (seat / "login.json", seat / "seat.json", seat):
                    os.chown(entry, 1000, 1000)
        _json(lease, {"name": project.name, "phase": "prepared", "opening_snapshot": fixture["opening_snapshot"],
                      "client_sha256": CIRCLE_SHA256})
    state = _read(lease)
    if state.get("opening_snapshot") != fixture["opening_snapshot"]:
        raise RuntimeError("realm belongs to a different opening fixture")
    project.run("up", "-d", "--no-build", "--no-recreate", "worldserver", "bnetserver",
                *(f"player-{i+1}" for i in range(len(roster))))
    players = []
    for i, row in enumerate(roster):
        addr = _out(project.compose + ["port", "worldserver", str(RPC_BASE+i)], env=env)
        host, port = addr.rsplit(":", 1)
        if host != "127.0.0.1" or not port.isdigit():
            raise RuntimeError("player RPC must bind a private loopback port")
        players.append({"character": row["character"], "rpc_url": f"http://127.0.0.1:{port}/rpc"})
    verified = folder / "verified"
    client_sha256 = state.get("client_sha256")
    observations = _identity(players, guild, fixture["opening_snapshot"], not verified.exists(),
                             int(os.environ.get("ULDIR_LOGIN_TIMEOUT", "900")), client_sha256)
    log = folder / "logs/UldirEvents.log"
    if not log.is_file():
        raise RuntimeError(f"worldserver did not open encounter journal {log}")
    if not verified.exists():
        _json(verified, {"opening_snapshot": fixture["opening_snapshot"], "players": observations})
    return {"project": project.name, "realm_log": str(log), "players": players, "client_sha256": client_sha256}


def _opening_readiness(fleet, snapshot):
    from concurrent.futures import ThreadPoolExecutor
    from uldir.realm_bridge import RealmBridge

    projects = {info["project"] for info in fleet.values()}
    if len(projects) != len(fleet):
        raise ValueError("guilds must use distinct realm projects and databases")
    endpoints = [row["rpc_url"] for info in fleet.values() for row in info["players"]]
    if len(set(endpoints)) != len(endpoints):
        raise ValueError("guilds must use distinct private player RPC ports")
    journals = set()
    for guild, info in fleet.items():
        subject = RealmBridge(guild, Path(info["realm_log"]), [], snapshot)
        if len(info["players"]) != len(SEATS):
            raise ValueError(f"{guild}: expected {len(SEATS)} opening seats")
        if subject.lease_path.exists():
            raise ValueError(f"{guild}: use an unused allocation to qualify the opening")
        details = subject.log.stat()
        journal = (details.st_dev, details.st_ino)
        if journal in journals:
            raise ValueError(f"{guild}: expected a distinct native encounter journal")
        journals.add(journal)
        with subject.log.open("rb") as stream:
            subject.check_fresh_log(stream)

    def check(guild):
        return _identity(fleet[guild]["players"], guild, snapshot, True, 15, CIRCLE_SHA256)

    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=min(len(fleet), 4)) as pool:
        identities = dict(zip(fleet, pool.map(check, fleet)))
    return {"checked_unix_ms": time.time_ns() // 1_000_000, "elapsed_ms": round((time.monotonic() - started) * 1000),
            "live_seats": len(endpoints), "identities": identities}


def _refs(root, fixture):
    manuals = root / "manuals"
    manuals.mkdir(exist_ok=True)
    for name in ("journal.txt", "abilities.txt"):
        if not (manuals / name).exists():
            shutil.copy(Path(fixture["documents"]) / name, manuals / name)
    if not (manuals / "manual.txt").exists():
        shutil.copy(WORLD / "player_manual.txt", manuals / "manual.txt")
    if not (manuals / "sdk.txt").exists():
        shutil.copy(REPO / "bfa_player/sdk.txt", manuals / "sdk.txt")
    return manuals


@contextmanager
def _staging_lock(root):
    import fcntl
    root.mkdir(parents=True, mode=0o700, exist_ok=True)
    if root.stat().st_mode & 0o077:
        raise ValueError(f"the fixture contains private credentials; set permissions on {root} to 0700")
    with (root / ".stage.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def stage(scale, *, dry_run=False, smoke_only=False, realms_only=False, guild_count=None, difficulty="mythic",
          capacity_rehearsal=False):
    """Prepare the shared native template and publish a manifest after real player handshakes."""
    import re
    if difficulty != "mythic":
        raise ValueError("staging supports Mythic difficulty")
    count = resolve_guild_count(scale, guild_count)
    root = Path(os.environ.get("ULDIR_PRIVATE", "~/.local/share/uldir/fixture")).expanduser().resolve()
    allocation = os.environ.get("ULDIR_ALLOCATION", "")
    if allocation and (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,47}", allocation)):
        raise ValueError("ULDIR_ALLOCATION must be a short identifier")
    if capacity_rehearsal and (scale != "test" or count != 2 or not realms_only or smoke_only
                               or not re.fullmatch(r"capacity-[A-Za-z0-9][A-Za-z0-9_-]*", allocation)):
        raise ValueError("capacity rehearsals require two test guilds, --realms-only and ULDIR_ALLOCATION=capacity-<name>")
    out = root / "deployments" / scale
    if allocation:
        out = out / allocation
    race_guilds = 0 if smoke_only else count
    with_smoke = smoke_only or not realms_only
    plan = {"scale": scale, "difficulty": difficulty, "smoke_seats": int(with_smoke), "guilds": race_guilds,
            "race_seats": race_guilds * len(SEATS), "build": BUILD}
    purpose = "capacity-rehearsal" if capacity_rehearsal else None
    if purpose:
        plan["purpose"] = purpose
    if with_smoke:
        plan["smoke_manifest"] = str(out / "smoke.json")
    if not smoke_only:
        from uldir.policy import MODEL, REVISION, PRECISION
        plan["policy"] = {"model": MODEL, "revision": REVISION, "precision": PRECISION}
        plan["race_manifest"] = str(out / "realms.json")
        plan["stage_frozen_inference"] = not realms_only
    if dry_run:
        return {**plan, "dry_run": True}
    if not sys.platform.startswith("linux"):
        raise RuntimeError("run live staging on a Linux Docker Engine host")
    if root == REPO or root.is_relative_to(REPO) or REPO.is_relative_to(root):
        raise ValueError("ULDIR_PRIVATE must be separate from the repository")
    source = os.environ.get("ULDIR_CLIENT", str(root / "client"))
    with _staging_lock(root):
        from world.database import prepare_base
        marker = out / ".capacity-rehearsal"
        if marker.exists() and not purpose:
            raise ValueError("choose a separate allocation for the actual race")
        if purpose and not marker.exists():
            if out.exists() and any(out.iterdir()):
                raise ValueError("choose an unused allocation for the disposable capacity rehearsal")
            _write(marker, allocation + "\n")
        client = client_path(root, source)
        _run(["docker", "info"], stdout=subprocess.DEVNULL)
        version = _out(["docker", "compose", "version", "--short"])
        match = re.search(r"(\d+)\.(\d+)\.(\d+)", version)
        if not match or tuple(map(int, match.groups())) < (2, 24, 4):
            raise RuntimeError("HavenCore profiles require Docker Compose 2.24.4 or later")
        if not (REPO / "upstream/havencore/docker-compose.yml").is_file():
            _run(["git", "-C", REPO, "submodule", "update", "--init", "--depth", "1", "upstream/havencore"])
        build_dir = root / "build"
        build_dir.mkdir(exist_ok=True)
        recipe = _recipe()
        core = build_dir / ("core-" + recipe[:12])
        _run(["sh", WORLD / "prepare.sh", core])
        cfg = root / "compose.env"
        tag = "uldir-havencore:" + recipe[:16]
        key = root / "mysql-password"
        if not key.exists():
            _write(key, secrets.token_hex(24))
        if any(c in str(root) for c in ("\n", "\r", "'")):
            raise ValueError("unsupported private fixture path")
        _write(cfg, f"ULDIR_PRIVATE='{root}'\nDB_ROOT_PASSWORD={key.read_text()}\nULDIR_CORE_IMAGE={tag}\n")
        env = {**os.environ, "ULDIR_PRIVATE": str(root), "DB_ROOT_PASSWORD": key.read_text(),
               "ULDIR_CORE_IMAGE": tag}
        prepare_base(root, archive=os.environ.get("ULDIR_DB_ARCHIVE"))
        _assets(root, client, core)
        faults = problems(root)
        if faults:
            raise RuntimeError("\n".join(faults))
        _run(["docker", "build", "-t", tag, "--build-arg", "BUILD_JOBS="+env.get("BUILD_JOBS","2"),
              "-f", core / "docker/Dockerfile", core])
        _run(["docker", "build", "-t", "uldir-bfa-player:local", "-f", REPO / "bfa_player/Dockerfile", REPO])
        template = root / "templates" / recipe
        template.mkdir(parents=True, exist_ok=True)
        metadata = template / "template.json"
        if not metadata.exists():
            roster, native = _roster()
            lease = template / "template.lease"
            p, _ = _allocation(root, core, client, lease, env, roster, template=True)
            _write(p.folder / "native/roster", native)
            _seed_db(p, root, roster, template)
        fixture = _read(metadata)
        if not all(_digest(Path(fixture["sql"]) / (db+".sql")) == fixture["databases"][db] for db in DATABASES):
            raise ValueError("opening database dump changed since native provisioning")
        snapshot = fixture["opening_snapshot"]
        out.mkdir(parents=True, exist_ok=True)
        refs = _refs(root, fixture)
        if with_smoke:
            smoke = _deploy_guild(root, core, client, fixture, out, "smoke", True, env)
            _json(out / "smoke.json", {"purpose": "smoke", "build": BUILD, "opening_snapshot": snapshot,
                  "client_sha256": smoke["client_sha256"], "guild": "smoke", "realm_log": smoke["realm_log"],
                  "player": smoke["players"][0], "spell_id": 100780, "route": fixture["taloc"]["route"],
                  "entry_position": fixture["taloc"]["entry_position"]})
        result = {**plan, "opening_snapshot": snapshot, "manuals": str(refs), "template": str(metadata)}
        if not smoke_only:
            if not realms_only:
                from uldir.inference import ensure_inference
                result["inference"] = ensure_inference(root)
            # The host builds a single immutable agent-kernel image shared by all Prime sessions.
            _run(["docker", "build", "--build-arg", "PRIME_AGENT_VERSION="+(REPO/"prime-agent.version").read_text().strip(),
                  "-t", "uldir-seat:local", REPO / "runtime"])
            fleet = {}
            for i in range(count):
                guild = f"guild-{i}"
                fleet[guild] = _deploy_guild(root, core, client, fixture, out, guild, False, env)
            manifest = out / "realms.json"
            if manifest.exists():
                previous = _read(manifest)
                _json(manifest, {**previous, "build": BUILD, "opening_snapshot": snapshot, "guilds": fleet})
            else:
                readiness = _opening_readiness(fleet, snapshot)
                record = {"build": BUILD, "opening_snapshot": snapshot, "client_sha256": CIRCLE_SHA256,
                          "guilds": fleet, "opening_readiness": readiness}
                if purpose:
                    record.update(purpose=purpose, allocation=allocation, entry_position=fixture["taloc"]["entry_position"])
                _json(manifest, record)
                result["verified_race_seats"] = readiness["live_seats"]
        return result
