#!/usr/bin/env bash
# Compiles and runs the prototype of the simulation in the graphics card.
# Usage: prototypes/gpu/run.sh CELLS STEPS [VARIANTS]
# STEPS is how many to do before comparing the result with the processor, multiple of 12. With 0
# it measures the milliseconds per step. VARIANTS like "64_3_0 64_2_2": cells per side of the tile with its
# border, steps per pass, and format of the fields (0: 32 bits, 2: 16 bits). Without them, all.
set -euo pipefail
cd "$(dirname "$0")/../.."
PATH="$PWD/vendor/system/glslang-bin/bin:$PATH"
out=build/gpu_prototype
mkdir -p $out
for tile in 48 56 64 72 80; do for steps in 2 3 4; do for format in 0 2; do
    [ $tile -gt $((8 * steps + 8)) ] || continue
    echo "$tile $steps $format"
done; done; done | xargs -P8 -L1 sh -c 'glslang -V --quiet -DT=$0 -DSTEPS=$1 -DFORMAT=$2 -o build/gpu_prototype/tile_$0_$1_$2.spv prototypes/gpu/tile.comp'
g++ -std=c++20 -O3 -fno-exceptions -fno-rtti -fno-threadsafe-statics -DDEBUG_BUILD=0 -w -Isrc -isystem vendor/vulkan-headers/include \
    prototypes/gpu/tile.cpp -o $out/tile -Lvendor/lib -lvulkan -lm
$out/tile "$@" 2> >(grep -v MESA >&2)
