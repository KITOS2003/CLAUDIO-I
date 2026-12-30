#!/usr/bin/env bash
# Checks the images that the program writes, decoding them with zlib.
set -euo pipefail
. "$(dirname "$0")/common.sh"
mkdir -p "$out/image_checks"
gcc $flags -g -fsanitize=address,undefined -fno-sanitize-recover=all tools/image_checks.cpp -o "$out/image_checks/program" -lm
# The arena is never freed
ASAN_OPTIONS=detect_leaks=0 "$out/image_checks/program" "$out/image_checks"
for i in {0..5}; do python3 tools/image_checks.py "$out/image_checks/image_$i.png" "$out/image_checks/image_$i.raw"; done
rm -r "$out/image_checks"
