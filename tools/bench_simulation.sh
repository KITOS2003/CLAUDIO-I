#!/usr/bin/env bash
# Time of the preparation and milliseconds per step, without graphics, and a hash
# of the results. Usage: [THREADS=8] [SCENE=scenes/basics/obstacles.scene] tools/bench_simulation.sh [COMMIT]
# With a commit, also runs that version: equal hashes are equal results, bit by bit.
# It has to be one with the leapfrog.
set -euo pipefail
. "$(dirname "$0")/common.sh"
versions=now
[ -z "${1:-}" ] || versions="before now"
for version in $versions; do
    from=$root; [ $version = now ] || from=$(source_of "$1")
    for program in bench hash; do gcc $flags -DDEBUG_BUILD=0 -O3 -I"$from/src" tools/${program}_simulation.cpp -o "$out/${program}_$version" -lm; done
done
for version in $versions; do echo "$version, hashes:"; "$out/hash_$version" 128 700; done
for cells in 512 1024 2048 4096; do
    # Taking turns, the speed of the processor changes with its temperature
    for round in 1 2 3; do
        for version in $versions; do echo "$cells $version: $("$out/bench_$version" $cells ${THREADS:-8} 0.5 "${SCENE:-scenes/basics/obstacles.scene}" 0)"; done
    done
done
