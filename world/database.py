"""Prepare the private HavenCore release and qualify a fresh MySQL template."""

import hashlib
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory


RELEASE = "https://github.com/HavenWoW/BFA-HavenCore/releases/tag/Databases2"
DOWNLOAD = "https://mega.nz/file/GJwxACJY#wmgeTGBuCOfqMtffEUSBNTudlCrZwHPaLuvUCO6msFc"
ARCHIVE = "ad1e702082c9bec3c73f7c38f8d54782d322a65ddc457134152d9e77b0d13885"
SQL = {
    "bfa_auth": "1f6dc7f74d62fe3c607a66f3bec664234b085a588bbebb6d3badc49c8c27363f",
    "bfa_characters": "4362327a53dda4ee16fb6dae9a9a44a813019b7d0875c0e7327b9bfbbfc01432",
    "bfa_hotfixes": "353bc77896f3f93e3f4d1844c3c6cc6abdc29d47fdd55bb1a9736455d6f5987b",
    "bfa_world": "6e0c00ec311332e06ab2a3d6044bd7dbb11c772c73ab0300928ce04f7a33410d",
}
CORE = "4f48340b9b0c2db96ba21e5297d8dd342da1a1b8"
UPDATES_DIGEST = "2d074da0e51d51a94f475e7bdc24c9ada03d4345f111dc0f52dad29f8b118456"


def verify_file(path, expected):
    with path.open("rb") as src:
        actual = hashlib.file_digest(src, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"{path.name}: expected {expected}, got {actual}")


def _extract(tar, archive, member, dest):
    # Extract exactly one named member to stdout. Archive paths never become paths on the host.
    with dest.open("xb") as out:
        subprocess.run([tar, "-xOf", str(archive), member], stdout=out, check=True)


def prepare_base(private_root, *, archive=None):
    """Install only the four verified dumps. Existing files are checked and kept."""
    private = Path(private_root)
    private.mkdir(mode=0o700, parents=True, exist_ok=True)
    dest = private / "sql"
    dest.mkdir(mode=0o700, exist_ok=True)
    expected = {name + ".sql" for name in SQL}
    if any(p.name not in expected for p in dest.glob("*.sql")):
        raise ValueError("unexpected .sql file in private sql/; the upstream importer runs all of them")
    missing = []
    for schema, digest in SQL.items():
        path = dest / (schema + ".sql")
        if path.exists():
            verify_file(path, digest)
        else:
            missing.append(schema)
    receipt = {"release": RELEASE, "archive_sha256": ARCHIVE, "schemas": dict(SQL)}
    if not missing:
        return receipt

    tar = shutil.which("bsdtar") or (shutil.which("tar") if os.name == "nt" else None)
    if not tar:
        raise RuntimeError("install libarchive-tools (bsdtar) for the HavenCore RAR archives")
    with TemporaryDirectory(dir=private, prefix=".databases-") as tmp:
        work = Path(tmp)
        source = Path(archive) if archive is not None else private / "DatabasesV1.1.rar"
        if archive is None and not source.exists():
            downloader = shutil.which("megadl")
            if not downloader:
                raise RuntimeError("install megatools or supply the DatabasesV1.1.rar release archive")
            part = work / "release.rar"
            subprocess.run([downloader, "--ignore-config-file", "--no-progress", "--path", str(part), DOWNLOAD],
                           check=True)
            verify_file(part, ARCHIVE)
            try:
                os.link(part, source)
            except FileExistsError:
                pass
        verify_file(source, ARCHIVE)
        for schema in missing:
            inner = work / (schema + ".rar")
            sql = work / (schema + ".sql")
            _extract(tar, source, inner.name, inner)
            _extract(tar, inner, sql.name, sql)
            verify_file(sql, SQL[schema])
            try:
                os.link(sql, dest / sql.name)
            except FileExistsError:
                verify_file(dest / sql.name, SQL[schema])
    return receipt


def update_files(core):
    """Read the same filename order as HavenCore UpdateFetcher. Verify the pinned tree."""
    root = Path(core)
    rows = []
    inventory = []
    for schema in SQL:
        directory = root / "sql/updates" / schema.removeprefix("bfa_")
        for path in sorted(directory.glob("*.sql")):
            content = path.read_bytes()
            blob = hashlib.sha1(b"blob " + str(len(content)).encode() + b"\0" + content).hexdigest()
            inventory.append(path.relative_to(root).as_posix().encode() + b"\0" + blob.encode() + b"\n")
            rows.append((schema, path, hashlib.sha1(content).hexdigest().upper()))
    if hashlib.sha256(b"".join(sorted(inventory))).hexdigest() != UPDATES_DIGEST:
        raise ValueError(f"SQL updates must match HavenCore {CORE}; use the pinned Linux checkout")
    return rows


def _query(command, schema, sql):
    result = subprocess.run([*command, schema], input=sql, check=True, stdout=subprocess.PIPE)
    return result.stdout.decode("utf-8").strip()


def apply_updates(core, mysql_command):
    """Apply missing updates to a disposable template using the native updates table.

    mysql_command ends with mysql --batch --skip-column-names. A new process for
    each file preserves upstream session semantics. A failed DDL file poisons this
    template so a later run cannot silently replay a half-applied update.
    """
    files = update_files(core)
    applied = {}
    for schema in SQL:
        command = [*mysql_command, schema]
        history = _query(mysql_command, schema, b"SELECT name, COALESCE(hash, '') FROM updates;")
        recorded = {}
        for row in history.splitlines():
            filename, _, sha1 = row.partition("\t")
            recorded[filename] = sha1
        _query(mysql_command, schema,
               b"CREATE TABLE IF NOT EXISTS uldir_stage_migration (slot TINYINT PRIMARY KEY, name VARCHAR(200));")
        incomplete = _query(mysql_command, schema, b"SELECT name FROM uldir_stage_migration;")
        if incomplete:
            raise ValueError(f"{schema}: interrupted while applying {incomplete}; restore a fresh template")
        applied[schema] = 0
        for db, path, digest in files:
            if db != schema:
                continue
            if path.name in recorded:
                if recorded[path.name].upper() != digest:
                    raise ValueError(f"{schema}/{path.name}: installed and pinned migration hashes differ")
                continue
            # Filenames come from the checked Git inventory. Hex literals also handle apostrophes.
            name = ("0x" + path.name.encode().hex()).encode()
            _query(mysql_command, schema, b"INSERT INTO uldir_stage_migration VALUES (1," + name + b");")
            with path.open("rb") as src:
                try:
                    subprocess.run(command, stdin=src, stdout=subprocess.DEVNULL, check=True)
                except subprocess.CalledProcessError as exc:
                    raise RuntimeError(f"{schema}/{path.name} failed; restore a fresh template") from exc
            _query(mysql_command, schema, b"START TRANSACTION; INSERT INTO updates (name,hash,state,speed) VALUES ("
                   + name + b",'" + digest.encode() + b"','RELEASED',0); DELETE FROM uldir_stage_migration; COMMIT;")
            applied[schema] += 1
    bind_sockets(mysql_command)
    qualify(mysql_command)
    return applied


def bind_sockets(mysql_command):
    """Bind the two Mythic Matrix sockets in a disposable template before the world starts."""
    sql = Path(__file__).with_name("sockets.sql").read_bytes()
    if _query(mysql_command, "bfa_world", sql) != "1":
        raise ValueError("expected both Mythic Matrix sockets beside their scripted drive in bfa_world")


def qualify(mysql_command):
    """Check stored realm build, raid scripting, access and the exterior/interior portal pair."""
    checks = {
        "bfa_auth": "SELECT EXISTS(SELECT 1 FROM realmlist WHERE id=1 AND gamebuild=35662)",
        "bfa_characters": "SELECT COUNT(*)=0 FROM characters",
        "bfa_hotfixes": "SELECT COUNT(*) > 0 FROM information_schema.tables WHERE table_schema=DATABASE() AND table_name='item_sparse'",
        "bfa_world": """SELECT
            EXISTS(SELECT 1 FROM spawn_group_template WHERE groupId=0)
            AND EXISTS(SELECT 1 FROM instance_template WHERE map=1861 AND script='instance_uldir')
            AND EXISTS(SELECT 1 FROM access_requirement WHERE mapId=1861 AND difficulty=16)
            AND (SELECT COUNT(*)=8 AND COUNT(DISTINCT c.id)=8
                 FROM creature c JOIN creature_template t ON t.entry=c.id
                 WHERE c.map=1861 AND FIND_IN_SET('16',c.spawnDifficulties)
                 AND (t.entry,t.ScriptName) IN ((137119,'boss_taloc'),(135452,'boss_mother'),
                     (133298,'boss_fetid_devourer'),(134445,'boss_zekvoz'),(134442,'boss_vectis'),
                     (138967,'boss_zul'),(134546,'boss_mythrax'),(132998,'boss_ghuun')))
            AND EXISTS(SELECT 1 FROM creature_template WHERE entry=163405 AND ScriptName='boss_ghuun_non_static')
            AND EXISTS(SELECT 1 FROM areatrigger_teleport WHERE ID=-111 AND PortLocID=6552)
            AND EXISTS(SELECT 1 FROM areatrigger_teleport WHERE ID=-112 AND PortLocID=6551)
            AND EXISTS(SELECT 1 FROM world_safe_locs WHERE ID=6551 AND MapID=1642)
            AND EXISTS(SELECT 1 FROM world_safe_locs WHERE ID=6552 AND MapID=1861)""",
    }
    for schema, sql in checks.items():
        if _query(mysql_command, schema, sql.encode()) != "1":
            raise ValueError(f"{schema}: database failed Uldir base-template qualification")
