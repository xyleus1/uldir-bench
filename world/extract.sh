#!/bin/sh
# Input and outputs are bind-mounted on the private host.
set -eu
jobs=$(getconf _NPROCESSORS_ONLN)
jobs=$(printenv BUILD_JOBS || echo "$jobs")
cmake -S /src -B /build -G Ninja -DTOOLS=1 -DSCRIPTS=none -DWITHOUT_GIT=1 -DCMAKE_BUILD_TYPE=Release
cmake --build /build -j"$jobs" --target mapextractor vmap4extractor vmap4assembler mmaps_generator
tool() { find /build -type f -name "$1" -executable -print -quit; }
cd /output
"$(tool mapextractor)" -i /client -o /output -e 15
"$(tool vmap4extractor)" -d /client
mkdir -p vmaps mmaps
"$(tool vmap4assembler)" Buildings vmaps
"$(tool mmaps_generator)" 1642 --threads "$jobs"
"$(tool mmaps_generator)" 1861 --threads "$jobs"
