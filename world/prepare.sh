#!/bin/sh
# One patched checkout per build, shared by all guilds.
set -eu
world=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
upstream=${HAVENCORE_SOURCE:-"$world/../upstream/havencore"}
target=${1:?usage: sh world/prepare.sh /absolute/private/build-dir}
pin=4f48340b9b0c2db96ba21e5297d8dd342da1a1b8
if [ ! -e "$target" ]; then
    git clone --quiet --no-checkout -- "$upstream" "$target"
    git -C "$target" checkout --quiet --detach "$pin"
fi
if [ "$(git -C "$target" rev-parse HEAD)" != "$pin" ]; then
    echo "HavenCore checkout must be at $pin" >&2
    exit 1
fi
# Keep fixture creation out of the game-facing adapter. Only the template mounts the roster.
if ! git -C "$target" apply --reverse --check "$world/staging.patch" 2>/dev/null; then
    git -C "$target" apply "$world/staging.patch"
fi
cp "$world/stage_players.cpp" "$target/src/server/scripts/Custom/stage_players.cpp"
if git -C "$target" apply --reverse --check "$world/havencore.patch" 2>/dev/null; then
    echo "Uldir patch already present at $target"
else
    git -C "$target" apply --check "$world/havencore.patch"
    git -C "$target" apply "$world/havencore.patch"
fi
