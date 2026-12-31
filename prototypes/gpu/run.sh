#!/usr/bin/env bash
# Compiles and runs the prototype of the simulation in the graphics card.
# Usage: prototypes/gpu/run.sh CELLS STEPS "VARIANTS" [SCENES]
# STEPS is how many to do before comparing the result with the processor, multiple of 12. With 0 it
# measures the milliseconds per step. A variant is like 64_3_0_0: cells per side of the tile with its border, steps
# per pass, format of the fields (0: 32 bits, 2: 16 bits), and if tiles with boundaries keep the coefficients
# (1) or read them in each stage (0). SCENES are files, by default the empty box.
set -euo pipefail
cd "$(dirname "$0")/../.."
PATH="$PWD/vendor/system/glslang-bin/bin:$PATH"
out=build/gpu_prototype
mkdir -p $out
cells=$1 steps=$2 variants=$3; shift 3
[ $# -gt 0 ] || set -- prototypes/gpu/box.scene
for variant in $variants; do
    IFS=_ read -r tile pass format once <<< "$variant"
    for kind in "0 0 0 0" "1 0 $once 0" "1 1 $once 0" "0 0 0 1" "1 0 $once 2" "1 1 $once 2"; do
        read -r mixed slopes loads layers <<< "$kind"
        glslang -V --quiet -DT=$tile -DSTEPS=$pass -DFORMAT=$format -DMIXED=$mixed -DSLOPES=$slopes -DLOADS_ONCE=$loads -DVERTICES=0 -DLAYERS=$layers \
            -o $out/tile_${tile}_${pass}_${format}_${mixed}_${slopes}_${loads}_$layers.spv prototypes/gpu/tile.comp
    done
done
g++ -std=c++20 -O3 -fno-exceptions -fno-rtti -fno-threadsafe-statics -DDEBUG_BUILD=0 -Wall -Wextra -Wno-missing-field-initializers -Isrc \
    -isystem vendor/vulkan-headers/include prototypes/gpu/tile.cpp -o $out/tile -Lvendor/lib -lvulkan -lm
for scene in "$@"; do
    for variant in $variants; do $out/tile "$scene" $cells $steps $variant 2> >(grep -v MESA >&2); done
done
