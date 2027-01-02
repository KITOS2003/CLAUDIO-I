#!/usr/bin/env bash
# Saves an image of the window, with the interface, to build/tools/NAME.png
# SELECT is the index of a shape or "all", SELECT_PULSE the one of a pulse, a beam or a charge, MENU=x,y makes a right click there.
# REFERENCES=i,j are the shapes that the selected one is aligned with.
# QUANTITY and PALETTE are indices, BOOST is "Weak waves" and AUTOMATIC=1 the automatic range.
# MEASURES=1 adds two probes and a profile, and PROFILE=x0,y0,x1,y1 only that one.
# METERS="V-0.5,0.2,-0.5,-0.2 A0.2,0.3,0.2,0.7" adds meters of voltage and of current, Q and F the ones of charge and flux. POWERS=1 shows the power of each element.
# BROWSER=text opens the scene browser and searches for that, that can be empty.
# FRAMES=200 PACE=0.016667 saves a later frame, for the frames per second of a paused program in a screen of 60 Hz.
# FIELD_LINES=1 and EQUIPOTENTIALS=1 show the electric field lines and the equipotential ones.
# STATISTICS=1 shows the statistics of the charges, FRAMES and PACE as above give them a history.
# WINDOW_HEIGHT=1300 with SCREEN_HEIGHT=1400 makes a taller window.
# LENSES=1 draws only the fill of the lenses and conductors, 2 only their outlines, and 3 nothing of them.
# ARROWS=1 shows the arrows of the energy flow, 2 the ones of the electric field, and 3 the ones of the current. DRAG=i,x,y drags shape i that far from its place.
# Usage: [SELECT=1] [REFERENCES=0,2] [MENU=640,400] tools/screenshot.sh NAME [options of the program]
set -euo pipefail
. "$(dirname "$0")/common.sh"
[ -n "${1:-}" ] || { echo "usage: $0 NAME [options]" >&2; exit 1; }
name=$1; shift
build_options="-O1 -DDEBUG_BUILD=0" build_program "$root" "$name"
start_weston
CAPTURE_UI=1 UNTIL=${UNTIL:-0.3} CAPTURE="$out/$name.capture" timeout 40 "build/tools_$name" "$@" > "$out/$name.log" 2>&1 || { cat "$out/$name.log"; exit 1; }
python3 tools/screenshot.py "$out/$name.capture" "$out/$name.png"
rm "$out/$name.capture" "build/tools_$name"
echo "$out/$name.png"
