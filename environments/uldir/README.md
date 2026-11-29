# Mythic Uldir

The `uldir-raid` Verifiers task runs independent twenty-player guilds. A pull becomes a public replay after the trusted realm reports its outcome. The players keep their Prime Agent sessions through wipes and can review or share findings before their next pull.

## Setup on Linux or WSL

Run these commands from the repository root. Verifiers comes from the commit pinned by Prime RL. Put the same seat image on each runtime worker.

```sh
git submodule update --init --depth 1 upstream/msgboard upstream/prime-rl
git -C upstream/prime-rl -c url.https://github.com/.insteadOf=git@github.com: submodule update --init --depth 1 deps/verifiers
uv venv --python 3.12
. .venv/bin/activate
SETUPTOOLS_SCM_PRETEND_VERSION_FOR_VERIFIERS=0.4.1 uv pip install --prerelease=allow -e upstream/prime-rl/deps/verifiers -e upstream/msgboard
uv pip install --no-deps -e . -e environments/uldir
docker build -t uldir-seat:local runtime
python -m uldir run --scale test --dry-run
```

For a live run, `python -m uldir stage --scale test` starts the Qwen3-8B server, checks its tool calls and returns the private paths to the realm manifest and player references. The frozen launcher selects the staged paths automatically. Workers can override them with `ULDIR_REALMS` and `ULDIR_MANUALS`. Both fleet sizes use ordinary game clients and the native encounter log. [Staging and smoke test](../../world/README.md) · [Race configuration](../../configs/uldir/race.toml) · [Training](../../training/README.md)

Put the player-facing game manual, encounter journal and ability reference in `$ULDIR_MANUALS/manual.txt`, `journal.txt` and `abilities.txt` on the worker. The environment includes a short Lua SDK reference, which `sdk.txt` can replace with the bridge's full documentation. The race receipt records a digest for each document served. Guilds share their board only with other guilds in the same race.

The separate `uldir-relay` package entry point preserves the original three-seat fixture for offline development and CI. The `test` scale always means two full raid guilds.
