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

## Supply the starting data

Keep the following files outside Git. Obtain compatible SQL dumps through the HavenCore project and extract your own matching client data. The base dumps and client files are absent from the public fork. Uldir is map 1861. Its terrain, collision and navigation files must be present to test movement. The preflight checks names and nonempty files. Compatibility and historical tuning require an in-game check. [Upstream data requirements](https://github.com/HavenWoW/BFA-HavenCore/blob/4f48340b9b0c2db96ba21e5297d8dd342da1a1b8/docker/README.md#2-getting-whats-missing-not-included-in-the-repo)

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

## Connect the SDK

The trusted BfA client bridge joins the worldserver network namespace. From there, `127.0.0.1` reaches Battle.net at TCP 1119, login REST at 8081, the realm at 8085, and the separate in-instance connection at 8086. In the staged database point the realm's advertised address and local address to loopback for that layout. Use ordinary player accounts provisioned in the starting dump. Expose only the bridge's player API to the model workers. A successful TCP probe checks routing. A bridge acceptance run must authenticate, select the intended character, enter map 1861 on difficulty 16, observe one spellcast, and reconnect to the same character and lockout. LEEROY's Wrath protocol cannot perform that BfA login. [Upstream connection details](https://github.com/HavenWoW/BFA-HavenCore/blob/4f48340b9b0c2db96ba21e5297d8dd342da1a1b8/docker/README.md#8-creating-an-account-and-connecting-the-game-client)

## Validate the patched encounter

The patch preserves the upstream one-based lockout ids. Both G'huun bodies share slot eight, and the mobile body awards the kill. It restores the normal door-state handler, terminates the door table and removes Mythic energy on matrix pickup. A candidate per-spawn handler consumes the carrier aura on an in-range socket interaction and accepts opposite sockets up to 3,000 server milliseconds apart. Two valid deliveries propose one 35-energy charge. Confirm the amount, spell effects, socket object types, spawn/respawn behavior and both phase transitions on the supplied database and historical footage before using real scores. [Raid journal as published in 2018](https://www.wowhead.com/guide/uldir-raid-boss-abilities-and-encounter-journal-5860)

1. In a disposable staging realm, inspect both socket interactions and preserve the spawn GUIDs, entries, coordinates and original script names. If they are gameobjects, set `@left_guid` and `@right_guid` in one MySQL session on `bfa_world` and source [sockets.sql](sockets.sql) in that same session. It binds only two validated rows. If the objects use another interaction type or already have other handlers, inspect the originals before wiring the native deposit hook. Restart the realm after changing script bindings.
2. Pick up an orb and check that drive energy stays put. Use one socket only, repeat the same click with the spent carrier, test an opposite-side deposit at 3,001 ms, and wipe with one deposit pending. None should increase energy. A valid pair at or below 3,000 ms should produce one charge. Capture the drive's actual power and phase in each replay. The candidate checks the destination socket and carrier aura. Orb identity across throws, original lane, carrier lockout and restart of a new orb wave still need validation against a real client trace. Timing checks can first run against the same C++ header used by the server.
3. Kill the mobile G'huun and read the realm log. A successful real progression run needs one accepted `done` event per boss in one instance, intact after a restart, and matching in-game and persisted boss state. Verify a static despawn and a wipe never record a kill.

```sh
c++ -std=c++17 -I"$CORE_BUILD/src/server/scripts/Zandalar/Uldir" world/check_relay.cpp -o "$CORE_BUILD/check_relay"
"$CORE_BUILD/check_relay"
```

The trusted realm stream emits `ULDIR_EVENT {"v":1,"instance":42,"map":1861,"difficulty":16,"boss":"ghuun","state":"done","tick_ms":31415}` for accepted encounter transitions. The socket handler emits `ULDIR_RELAY` with `v, instance, map, difficulty, side, charge, tick_ms`. Charge is 0 or 1. Read `/opt/bfacore/bin/Logs/UldirEvents.log` on the realm's private log volume. Only the native `server.uldir` logger writes there. The controller adds guild and process identity from that realm and tracks its read offset. Chat and uploaded player logs are unsuitable scorer inputs. The 32-bit tick can wrap and restarts have separate clock origins. A world snapshot can preserve the roster and database state. HavenCore's multithreaded game, spell and loot RNG have no verified global deterministic seed here. Realms initialized from the same fixture can diverge.

Method raced on patch 8.0 in September 2018. The emulator's later 8.3.7 client compatibility establishes the transport version. Boss health and spells, items and traits, spawn behavior and hotfixes need a separate comparison to that race.
