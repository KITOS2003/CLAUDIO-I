#!/usr/bin/env bash
# Compiles the shaders to headers. Used by build.sh and tools/common.sh, that have glslang in the PATH.
# Usage: tools/compile_shaders.sh SHADERS_DIRECTORY OUTPUT_DIRECTORY
set -euo pipefail
from=$1 out=$2
compile() { glslang -V --quiet --vn "$2_spirv" -o "$out/$2.spirv.h" "${@:3}" "$from/$1"; } # file, name of the result, definitions

for shader in "$from"/*; do
    shader=$(basename "$shader")
    case $shader in
        # The kinds of tiles, see GpuSimulation in src/gpu_simulation.h, with 32 and 16 bits
        simulation_steps.comp)
            for bits in 32 16; do
                for variant in "plain 0 0 0" "mixed 1 0 0" "slopes 1 1 0" "simple_layers 0 0 1" "layers 1 0 2" "layers_slopes 1 1 2"; do
                    read -r name mixed slopes layers <<< "$variant"
                    compile $shader simulation_${bits}_$name -DBITS=$bits -DMIXED=$mixed -DSLOPES=$slopes -DLAYERS=$layers
                done
            done;;
        simulation_vertices.comp) for bits in 32 16; do compile $shader simulation_${bits}_vertices -DBITS=$bits; done;;
        *) compile $shader ${shader/./_};;
    esac
done
