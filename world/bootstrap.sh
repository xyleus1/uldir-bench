#!/bin/sh
# Install the pinned evaluation environment from an Uldir Bench checkout.
set -eu
repo=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
cd "$repo"
if ! command -v bsdtar >/dev/null || ! command -v megadl >/dev/null || ! docker compose version >/dev/null 2>&1 || ! command -v uv >/dev/null; then
    # The deployment host is the Ubuntu Deep Learning AMI. Keep its GPU driver.
    if [ "$(id -u)" = 0 ]; then elevate() { "$@"; }; else elevate() { sudo "$@"; }; fi
    elevate apt-get update
    set -- libarchive-tools megatools python3-venv
    if ! command -v docker >/dev/null; then set -- "$@" docker.io; fi
    if ! docker compose version >/dev/null 2>&1; then
        if apt-cache show docker-compose-plugin >/dev/null 2>&1; then set -- "$@" docker-compose-plugin
        else set -- "$@" docker-compose-v2; fi
    fi
    elevate apt-get install -y --no-install-recommends "$@"
fi
if ! command -v uv >/dev/null; then
    python3 -m venv .runtime/bootstrap-uv
    .runtime/bootstrap-uv/bin/pip install uv==0.13.10
    PATH="$repo/.runtime/bootstrap-uv/bin:$PATH"
fi
docker info >/dev/null
git submodule update --init --depth 1 upstream/havencore upstream/leeroy upstream/msgboard upstream/prime-rl
git -C upstream/prime-rl -c url.https://github.com/.insteadOf=git@github.com: submodule update --init --depth 1 deps/verifiers
if [ ! -x .venv/bin/python ]; then uv venv --python 3.12 .venv; fi
SETUPTOOLS_SCM_PRETEND_VERSION_FOR_VERIFIERS=0.4.1 uv pip install --python .venv/bin/python --prerelease=allow -e upstream/prime-rl/deps/verifiers -e upstream/msgboard
uv pip install --python .venv/bin/python --no-deps -e . -e environments/uldir
docker build --build-arg PRIME_AGENT_VERSION="$(cat prime-agent.version)" -t uldir-seat:local runtime
.venv/bin/python -m uldir run --scale test --dry-run
