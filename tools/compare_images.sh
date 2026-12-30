#!/usr/bin/env bash
# Draws the same moments with the version of a commit and the current one, and
# compares the pixels. The images are saved in build/tools/images.
# Usage: tools/compare_images.sh COMMIT
set -euo pipefail
. "$(dirname "$0")/common.sh"
[ -n "${1:-}" ] || { echo "usage: $0 COMMIT" >&2; exit 1; }
build_program "$root" program_1
build_program "$(source_of "$1")" program_0
start_weston
images=$out/images; rm -rf "$images"; mkdir -p "$images"
names=()
capture() { # name, simulated time, options of the program
    local name=$1 version; export UNTIL=$2; shift 2
    names+=("$name")
    for version in 0 1; do CAPTURE="$images/$name.$version" timeout 40 "build/tools_program_$version" --scene scenes/basics/obstacles.scene "$@" > /dev/null 2>&1; done
}
capture 2d_1024 0.6 --grid 1024
capture 3d_300 0.6 --3d --grid 300
capture 3d_1024 0.6 --3d --grid 1024
capture walls 1.6 --3d --grid 1024
capture 3d_2048 0.6 --3d --grid 2048
CAMERA=-0.9,-1.2,0.35,1.0,-0.35 capture near 0.6 --3d --grid 1024
python3 tools/compare_images.py "$images" "${names[@]}"
