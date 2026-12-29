#!/usr/bin/env bash
# Time of the preparation and milliseconds per step, without graphics, and a hash
# of the results. Usage: tools/bench_simulation.sh [COMMIT]
# With a commit, also runs that version: equal hashes are equal results, bit by bit.
set -euo pipefail
. "$(dirname "$0")/common.sh"
versions=now
[ -z "${1:-}" ] || versions="before now"
for version in $versions; do
    from=$root; [ $version = now ] || from=$(source_of "$1")
    for program in bench hash; do gcc $flags -DDEBUG_BUILD=0 -O3 -I"$from/src" tools/${program}_simulation.cpp -o "$out/${program}_$version" -lm; done
done
for version in $versions; do echo "$version, hashes:"; "$out/hash_$version" 128 700; done
threads=${THREADS:-8}
for cells in 512 1024 2048 4096; do
    for version in $versions; do echo "$cells $version: $("$out/bench_$version" $cells $threads 0.5 2 0 2>&1 | tr '\n' ' ') ms per step"; done
done
