#!/usr/bin/env bash
# Usage: ./build.sh [debug|release] [double]
# Builds both configurations by default. The simulation uses float, with "double"
# it uses double and the names of the executables end in _double.
set -euo pipefail
cd "$(dirname "$0")"
for library in glfw vulkan imgui; do
    [ -f vendor/lib/lib$library.a ] || ./vendor.sh $library
done
mkdir -p build
PATH="$PWD/vendor/system/glslang-bin/bin:$PATH"

for shader in grid.vert grid.frag occlusion_heights.comp occlusion.comp; do
    name=${shader/./_}
    glslang -V --quiet --vn ${name}_spirv -o build/$name.spirv.h shaders/$shader
done

# The prototype of the simulation in the graphics card. Its variants are the ones of prototypes/gpu/run.sh
for bits in "32 -DFORMAT=0 -DSTEPS=3" "16 -DFORMAT=2 -DSTEPS=2"; do
    read -r name options <<< "$bits"
    options+=" -DT=64 -DLOADS_ONCE=0 -DVERTICES=1"
    glslang -V --quiet --vn gpu_${name}_plain_spirv -DMIXED=0 -DSLOPES=0 $options -o build/gpu_${name}_plain.spirv.h prototypes/gpu/tile.comp
    glslang -V --quiet --vn gpu_${name}_mixed_spirv -DMIXED=1 -DSLOPES=0 $options -o build/gpu_${name}_mixed.spirv.h prototypes/gpu/tile.comp
    glslang -V --quiet --vn gpu_${name}_slopes_spirv -DMIXED=1 -DSLOPES=1 $options -o build/gpu_${name}_slopes.spirv.h prototypes/gpu/tile.comp
    glslang -V --quiet --vn gpu_${name}_vertices_spirv $options -o build/gpu_${name}_vertices.spirv.h prototypes/gpu/vertices.comp
done

common="-std=c++20 -fno-exceptions -fno-rtti -fno-threadsafe-statics -Wall -Wextra -Wno-missing-field-initializers
    -Ibuild -isystem vendor/glfw/include -isystem vendor/vulkan-headers/include
    -isystem vendor/imgui -isystem vendor/imgui/backends -DIMGUI_USER_CONFIG=\"../../src/imgui_config.h\""
debug="-g -O0 -DDEBUG_BUILD=1 -fsanitize=undefined -fsanitize-trap=undefined"
release="-O3 -DDEBUG_BUILD=0"
# The run path is only used to find the window system libraries on NixOS.
# Linking with gcc instead of g++ keeps the C++ standard library out.
link="-Lvendor/lib -limgui -lglfw -lvulkan -lm -static-libgcc
    -Wl,-rpath,\$ORIGIN/../vendor/system/wayland/lib:\$ORIGIN/../vendor/system/libxkbcommon/lib"

configurations=""
suffix=""
for argument in "$@"; do
    case $argument in
        debug|release) configurations+=" $argument";;
        double) suffix=_double; common+=" -DUSES_DOUBLE=1";;
        *) echo "unknown option: $argument" >&2; exit 1;;
    esac
done

jobs=()
for configuration in ${configurations:-debug release}; do
    gcc $common ${!configuration} src/main.cpp -o build/ondas_$configuration$suffix $link &
    jobs+=($!)
    gcc $common ${!configuration} src/tests.cpp -o build/tests_$configuration$suffix -lm -static-libgcc &
    jobs+=($!)
done
for job in "${jobs[@]}"; do wait $job; done
ls build/ondas_* build/tests_*
