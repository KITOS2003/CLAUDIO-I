#!/usr/bin/env bash
# Draws the same moments with the simulation in the processor and in the graphics card, and compares
# the pixels. The images are saved in build/tools/images_devices. build/gpu_tests_release compares the numbers.
# Usage: tools/compare_devices.sh
set -euo pipefail
. "$(dirname "$0")/common.sh"
build_program "$root" program_devices
start_weston
images=$out/images_devices; rm -rf "$images"; mkdir -p "$images"
names=()
capture() { # name, simulated time, options of the program
    local name=$1 version devices=(processor graphics); export UNTIL=$2; shift 2
    names+=("$name")
    for version in 0 1; do CAPTURE="$images/$name.$version" timeout 40 build/tools_program_devices --device ${devices[$version]} "$@" > /dev/null 2>&1; done
}
capture obstacles_2d 0.9 --grid 1024
capture obstacles_3d 0.9 --grid 1024 --3d
capture laser 1.2 --grid 512 --scene laser
capture periodic 1.2 --grid 512 --3d --scene periodic
capture crystal 0.9 --grid 1024 --scene crystal
python3 tools/compare_images.py "$images" "${names[@]}"
rm build/tools_program_devices
