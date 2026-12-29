# Used by the other scripts. Everything they make goes to build/tools, except the
# programs with graphics: they look for the scenes in ../scenes, so they go to build.
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
out=$root/build/tools
mkdir -p "$out"
PATH="$root/vendor/system/glslang-bin/bin:$PATH"

flags="-std=c++20 -fno-exceptions -fno-rtti -fno-threadsafe-statics"
includes="-isystem vendor/glfw/include -isystem vendor/vulkan-headers/include -isystem vendor/imgui -isystem vendor/imgui/backends"
config='-DIMGUI_USER_CONFIG="../../src/imgui_config.h"'
libraries="-Lvendor/lib -limgui -lglfw -lvulkan -lm -static-libgcc
    -Wl,-rpath,$root/vendor/system/wayland/lib:$root/vendor/system/libxkbcommon/lib"

build_program() { # directory with src and shaders, name of the result, options of instrument.py
    local from=$1 name=$2 shader; shift 2
    python3 tools/instrument.py "$from/src" "$out/$name.src" "$@"
    for shader in "$from"/shaders/*; do
        shader=$(basename "$shader")
        glslang -V --quiet --vn "${shader/./_}_spirv" -o "$out/$name.src/${shader/./_}.spirv.h" "$from/shaders/$shader"
    done
    gcc $flags -I"$out/$name.src" -I"$from/src" $includes "$config" ${build_options:--O3 -DDEBUG_BUILD=0} "$out/$name.src/main.cpp" -o "build/tools_$name" $libraries
}

# Directory with src and shaders of a commit or, without one, the current ones
source_of() {
    [ -n "${1:-}" ] || { echo "$root"; return; }
    rm -rf "$out/before"; mkdir -p "$out/before"
    git archive "$1" src shaders | tar x -C "$out/before"
    echo "$out/before"
}

# Weston without a screen, stopped when the script ends. The window size is always the same
start_weston() {
    local weston=${WESTON:-$(command -v weston || true)}
    [ -n "$weston" ] || weston=$(nix --extra-experimental-features 'nix-command flakes' build nixpkgs#weston --no-link --print-out-paths | head -1)/bin/weston
    export WAYLAND_DISPLAY=ondas-tools-$$ DISPLAY=
    "$weston" --backend=headless --renderer=gl --width=1400 --height=900 --socket=$WAYLAND_DISPLAY --no-config --idle-time=0 > "$out/weston.log" 2>&1 &
    trap "kill $!" EXIT
    sleep 1.5
}
