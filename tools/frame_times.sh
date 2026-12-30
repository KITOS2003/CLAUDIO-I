#!/usr/bin/env bash
# Milliseconds of each part of a frame, in the real program at 60 fps.
# Usage: tools/frame_times.sh [COMMIT]   (with a commit, also measures that version)
# Variables: PACE (seconds per frame, 0 for no limit), PAUSE=1,
#     QUANTITY=1 (average amplitude), 2 (intensity), 3 (energy) or 4 (energy flow), CAMERA=x,y,z,yaw,pitch (3D), ZOOM=zoom,center_x,center_y (2D)
# Close other programs first.
set -euo pipefail
. "$(dirname "$0")/common.sh"
build_program "$root" program_1
versions=1
if [ -n "${1:-}" ]; then
    build_program "$(source_of "$1")" program_0
    versions="0 1"
fi
start_weston
export PACE=${PACE-0.016667}
for options in "--grid 1024" "--3d --grid 1024" "--grid 2048" "--3d --grid 2048"; do
    for version in $versions; do
        printf '%-18s %-7s' "$options" "$([ $version = 0 ] && echo "$1" | cut -c1-7 || echo now)"
        timeout 30 "build/tools_program_$version" --scene scenes/basics/obstacles.scene $options 2>&1 | grep -E 'fps|fatal'
    done
done
