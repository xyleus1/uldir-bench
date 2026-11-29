# Run one Uldir realm

HavenCore targets Battle for Azeroth 8.3.7 build 35662. Its Linux build already supplies GCC, CMake, MySQL 8.4, the database importer, Battle.net login and the world server. The overlay here gives each Compose project its own realm, database and configuration volumes. Build the image once for every guild on a worker. [Upstream Docker instructions](https://github.com/HavenWoW/BFA-HavenCore/blob/4f48340b9b0c2db96ba21e5297d8dd342da1a1b8/docker/README.md)

## Prepare the build

Use Git, Python 3.10+, Docker with BuildKit, and Compose 2.24.4 or newer on Linux. Run the commands from the Uldir Bench checkout. Choose an external directory on a Linux filesystem for the build.

```sh
git submodule update --init upstream/havencore
export CORE_BUILD="$HOME/.cache/uldir/havencore"
mkdir -p "$(dirname "$CORE_BUILD")"
sh world/prepare.sh "$CORE_BUILD"
export ULDIR_PRIVATE="$HOME/.local/share/uldir/fixture"
export DB_ROOT_PASSWORD="$(openssl rand -hex 24)"
# Retain this password privately for the life of these database volumes.
export GUILD=uldir-g01
WORLD="$(pwd)/world"
realm() {
    docker compose -p "$GUILD" -f "$CORE_BUILD/docker-compose.yml" -f "$WORLD/compose.yml" "$@"
}
realm --profile tools config --quiet
realm build worldserver
```

The default build uses two parallel compiler jobs. Set `BUILD_JOBS=1` on a small host. For a human test on the Docker host, append `-f "$WORLD/localhost.yml"` inside `realm()` before `"$@"`. It binds the four game ports to loopback. Use that overlay for only one realm on a host at a time.

For a native compile check before linking the full server, use HavenCore's own development container. These are the three translation units changed by the patch and they require no SQL dumps or client files.

```sh
realm build dev-builder
realm run --no-deps --rm -T dev-builder sh -ec '
    cmake -S /src -B /build -G Ninja -DSCRIPTS=static -DTOOLS=0 -DWITHOUT_GIT=1 -DNOPCH=1 -DCMAKE_BUILD_TYPE=Debug -DCMAKE_CXX_FLAGS_DEBUG="-O0 -g0"
    ninja -C /build -j1 src/server/scripts/CMakeFiles/scripts.dir/Zandalar/Uldir/boss_ghuun.cpp.o src/server/scripts/CMakeFiles/scripts.dir/Zandalar/Uldir/instance_uldir.cpp.o src/server/game/CMakeFiles/game.dir/Instances/InstanceScript.cpp.o
'
```

## Supply the starting data

Keep the following files outside Git. Obtain compatible SQL dumps through the HavenCore project and extract your own matching client data. The base dumps and client files are absent from the public fork. The preflight checks for nonempty terrain, collision and navigation samples on Zandalar (map 1642) and inside Uldir (1861). To validate the entrance, log an ordinary character into the staged save, walk through the portal and confirm its instance, Mythic difficulty and first Taloc pull on the server. Historical tuning requires separate encounter checks. [Upstream data requirements](https://github.com/HavenWoW/BFA-HavenCore/blob/4f48340b9b0c2db96ba21e5297d8dd342da1a1b8/docker/README.md#2-getting-whats-missing-not-included-in-the-repo)

```text
$ULDIR_PRIVATE/
  sql/{bfa_auth,bfa_characters,bfa_world,bfa_hotfixes}.sql
  client-data/{dbc,maps,vmaps,mmaps}/
```

```sh
python3 world/preflight.py "$ULDIR_PRIVATE"
realm up --wait mysql
# Run the importer only against a fresh guild database volume.
realm run --rm db-import
realm up -d --no-build worldserver bnetserver
realm logs -f worldserver bnetserver
```

Wait for the world-initialized message and complete a login and instance handoff. The upstream importer feeds every SQL dump to MySQL, and a failed import can leave partially populated databases. Use a fresh project name to retry an incomplete staging import. `realm down` stops a guild and retains its volumes. An existing guild resumes with `realm up -d --no-build worldserver bnetserver`. Several worlds can use the same read-only client data and image. Give each guild a distinct `GUILD` and import its own copy of the same validated starting dump. A base server dump alone does not reproduce Method's roster or equipment.

Record the built image ID, MySQL image digest, patch hash and private input hashes together at staging. The upstream Docker recipe uses distribution tags, which may resolve differently on a later build. The hashes can identify a fixture without publishing its contents.

## Start the staged guilds

Render the Compose configurations for the selected race size. This requires the HavenCore checkout and Compose CLI. It reads no private data and creates no containers. It checks every volume name, the namespace shared by each guild's login and world servers, and the absence of host ports and fixed container names.

```sh
export SCALE=test  # use real for a hundred guilds
python3 -m world.check_topology "$CORE_BUILD" --scale "$SCALE"
```

After validating **each guild's opening save** by logging in and inspecting the roster, equipment, lockout and location, record its SHA-256 in that guild's existing database volume. Set `OPENING_SHA256` to the digest of the validated common starting fixture.

```sh
printf '%s\n' "${OPENING_SHA256:?set the validated starting fixture digest}" |
    realm exec -T mysql sh -c 'umask 077; cat > /var/lib/mysql/.uldir-opening.sha256'
```

For a fleet already staged this way, the following Linux shell checks every project before starting any. Keep the same private environment and base/overlay files used for staging. Run from a shell with `set -e`. Two projects start at a time. Compose `start` uses existing containers and volumes. A previously played guild resumes from its current game state.

```sh
set -e
export CORE_BUILD WORLD OPENING_SHA256
printf '%s\n' "${OPENING_SHA256:?set the validated digest}" | grep -Eq '^[0-9a-f]{64}$'
projects=$(python3 -m world.check_topology "$CORE_BUILD" --scale "$SCALE" --names-only)
for GUILD in $projects; do
    for service in mysql worldserver bnetserver; do
        [ -n "$(realm ps -aq "$service")" ] || { echo "$GUILD missing $service" >&2; exit 1; }
    done
    mysql_id=$(realm ps -aq mysql)
    stamp=$(docker cp "$mysql_id:/var/lib/mysql/.uldir-opening.sha256" - | tar -xO)
    [ "$stamp" = "$OPENING_SHA256" ] || { echo "$GUILD starting fixture mismatch" >&2; exit 1; }
done
printf '%s\n' "$projects" | xargs -r -P 2 -n 1 sh -ec '
    guild=$1
    dc() { docker compose -p "$guild" -f "$CORE_BUILD/docker-compose.yml" -f "$WORLD/compose.yml" "$@"; }
    dc start mysql
    mysql_id=$(dc ps -aq mysql)
    while :; do
        case "$(docker inspect -f "{{.State.Status}} {{.State.Health.Status}}" "$mysql_id")" in
            "running healthy") break ;;
            "running starting") sleep 2 ;;
            *) echo "$guild database failed readiness" >&2; exit 1 ;;
        esac
    done
    dc start worldserver
    dc start bnetserver
' _
```

The first project owns `uldir-g01_mysql_data` and the network `uldir-g01_default`. The test fleet has two such projects and the real fleet has one hundred. Each project also has distinct config and judge-log volumes. A running process still needs the login and map-entry checks below before a guild is admitted to a race.

## Connect the SDK

The trusted BfA client bridge joins the worldserver network namespace. From there, `127.0.0.1` reaches Battle.net at TCP 1119, login REST at 8081, the realm at 8085, and the separate in-instance connection at 8086. In the staged database point the realm's advertised address and local address to loopback for that layout. Use ordinary player accounts provisioned in the starting dump. Expose only the bridge's player API to the model workers. A successful TCP probe checks routing. A bridge acceptance run must authenticate, select the intended character, enter map 1861 on difficulty 16, observe one spellcast, and reconnect to the same character and lockout. LEEROY's Wrath protocol cannot perform that BfA login. [Upstream connection details](https://github.com/HavenWoW/BFA-HavenCore/blob/4f48340b9b0c2db96ba21e5297d8dd342da1a1b8/docker/README.md#8-creating-an-account-and-connecting-the-game-client)

Set `ULDIR_REALMS` on the Verifiers worker to a private JSON file like this, using the actual SHA-256 of the validated entrance save and its fresh realm logs. A guild endpoint serves all twenty Method characters by name. For a daemon per character, replace the guild's `rpc_url` with `players`, a list of `{"character": "...", "rpc_url": "..."}` in opening roster order.

```json
{
  "build": 35662,
  "opening_snapshot": "<64 lower-case hex digits from the entrance save>",
  "guilds": {
    "guild-0": {"realm_log": "/srv/race/g01/UldirEvents.log", "rpc_url": "http://g01:8780/rpc"},
    "guild-1": {"realm_log": "/srv/race/g02/UldirEvents.log", "rpc_url": "http://g02:8780/rpc"}
  }
}
```

The BfA daemon is an outstanding deployment dependency. It must serve LEEROY-compatible `script.eval` and `events.query` for authenticated, character-scoped sessions. An invalid player script can return JSON-RPC error `-32010` with a player-facing explanation. The host also calls `race.identity` with `{"char": "<name>"}` before the clock starts. Its result supplies `character`, `guild`, `build`, `opening_snapshot`, `in_world`, `account_security`, `map`, `difficulty` and `at_entrance`. Derive these from the live character session and trusted realm staging, including ordinary account access (0), Zandalar (1642), Mythic (16), and a verified entrance position. Keep the operator network, paths and staging checks private. [Host bridge](../uldir/realm_bridge.py) · [Opening roster](../historical/README.md)

Each independent race needs freshly restored realms. Point `ULDIR_REALMS` at a directory of these manifests to lease a pool across concurrent workers. Workers must see the same private logs and their adjacent `.uldir-lease` files on a filesystem supporting exclusive creation. A pool used for gameplay stays claimed. After a worker crash, check that the old job has stopped and restore the entrance save and fresh log before clearing its marker.

The native log marks both pull boundaries with `unix_ms`. Keep HavenCore's synchronous logging (`Log.Async.Enable = 0`) and synchronize clocks across game hosts and player daemons. The recorder queries each player's ordered event stream and converts public combat and position events into milliseconds from pull start. Private chat, code and host logs stay outside the replay. At the winning kill's timestamp the scorer checks every guild's journal against credited progress. A script that started a fresh boss during review, or a delayed start or finish that changed the scoreboard, invalidates the measurement. [LEEROY event stream](https://github.com/pthm/leeroy/blob/e3d7b70c3e14e65fafc5fa02c6f8e7a8d8a46d90/azsdk/script/events.go)

## Validate the patched encounter

The patch preserves the upstream one-based lockout ids. Both G'huun bodies share slot eight, and the mobile body awards the kill. It restores the normal door-state handler, terminates the door table and removes Mythic energy on matrix pickup. A candidate per-spawn handler consumes the carrier aura on an in-range socket interaction and accepts opposite sockets up to 3,000 server milliseconds apart. Two valid deliveries propose one 35-energy charge. Confirm the amount, spell effects, socket object types, spawn/respawn behavior and both phase transitions on the supplied database and historical footage before using real scores. [Raid journal as published in 2018](https://www.wowhead.com/guide/uldir-raid-boss-abilities-and-encounter-journal-5860)

1. In a disposable staging realm, inspect both socket interactions and preserve the spawn GUIDs, entries, coordinates and original script names. Verify that each resolves to the same live drive creature, entry 136263, inside the script's 150-yard search radius. If the sockets are gameobjects, set `@left_guid` and `@right_guid` in one MySQL session on `bfa_world` and source [sockets.sql](sockets.sql) in that same session. It binds only two validated rows. If the objects use another interaction type or already have other handlers, inspect the originals before wiring the native deposit hook. Restart the realm after changing script bindings.
2. Pick up an orb and check that drive energy stays put. Use one socket only, repeat the same click with the spent carrier, deliver the opposite side late, and wipe with one deposit pending. None should increase energy. A valid pair at or below 3,000 ms should produce one charge. The C++ check exercises the exact 3,000/3,001 ms boundary. In game, aim several ticks to either side and compare the two server timestamps with the drive's actual power and phase. The candidate checks destination socket and carrier aura. Orb identity across throws, original lane, carrier lockout and restart of a new orb wave still need validation against a real client trace.
3. Kill the mobile G'huun and read the realm log. A successful real progression run needs one accepted `done` event per boss in one instance, intact after a restart, and matching in-game and persisted boss state. Verify a static despawn and a wipe never record a kill.

Once both spawn GUIDs have been verified, run the binding on a fresh staging copy and check that it reports two rows.

```sh
{
    printf 'SET @left_guid = %u, @right_guid = %u;\n' "${LEFT_GUID:?set verified left GUID}" "${RIGHT_GUID:?set verified right GUID}"
    cat "$WORLD/sockets.sql"
} | realm exec -T mysql sh -c 'MYSQL_PWD="$MYSQL_ROOT_PASSWORD" mysql -uroot bfa_world'
realm restart worldserver bnetserver
```

```sh
c++ -std=c++17 -I"$CORE_BUILD/src/server/scripts/Zandalar/Uldir" world/check_relay.cpp -o "$CORE_BUILD/check_relay"
"$CORE_BUILD/check_relay"
```

The trusted realm stream emits `ULDIR_EVENT {"v":1,"instance":42,"map":1861,"difficulty":16,"boss":"ghuun","state":"done","tick_ms":31415}` for accepted encounter transitions. The socket handler emits `ULDIR_RELAY` with `v, instance, map, difficulty, side, charge, tick_ms`. Charge is 0 or 1. Read `/opt/bfacore/bin/Logs/UldirEvents.log` on the realm's private log volume. Only the native `server.uldir` logger writes there. The controller adds guild and process identity from that realm and tracks its read offset. Chat and uploaded player logs are unsuitable scorer inputs. The 32-bit tick can wrap and restarts have separate clock origins. A world snapshot can preserve the roster and database state. HavenCore's multithreaded game, spell and loot RNG have no verified global deterministic seed here. Realms initialized from the same fixture can diverge.

Method raced on patch 8.0 in September 2018. The emulator's later 8.3.7 client compatibility establishes the transport version. Boss health and spells, items and traits, spawn behavior and hotfixes need a separate comparison to that race.
