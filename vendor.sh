#!/usr/bin/env bash
# Downloads the third party libraries into vendor/ and compiles them as static
# libraries. Only needs to run once (or after changing a version).
# Usage: ./vendor.sh [glfw|vulkan|imgui]   (compiles all of them by default)
set -euo pipefail
cd "$(dirname "$0")"
only=${1:-}
mkdir -p vendor/lib vendor/generated
cd vendor

fetch() { # directory, tag, url
    [ -d "$1" ] || git -c advice.detachedHead=false clone -q --depth 1 --branch "$2" "$3" "$1"
}
fetch glfw           3.5.1            https://github.com/glfw/glfw
fetch vulkan-headers v1.4.372         https://github.com/KhronosGroup/Vulkan-Headers
fetch vulkan-loader  v1.4.372         https://github.com/KhronosGroup/Vulkan-Loader
fetch libxkbcommon   xkbcommon-1.13.3 https://github.com/xkbcommon/libxkbcommon
fetch wayland        1.26.0           https://gitlab.freedesktop.org/wayland/wayland.git
fetch imgui          v1.93.1          https://github.com/ocornut/imgui

# Build tools (glslang, wayland-scanner) and the window system client libraries.
# The latter are shared with the graphics driver inside the process, so like the
# driver they can't be static. NixOS has no global library directory: links to
# them are kept in vendor/system, which also protects them from garbage collection.
if command -v nix > /dev/null; then
    mkdir -p system
    nix_link() { nix --extra-experimental-features 'nix-command flakes' build "nixpkgs#$1" --out-link "system/$2"; }
    nix_link 'wayland^out'         wayland
    nix_link 'libxkbcommon^out'    libxkbcommon
    nix_link 'glslang^bin'         glslang
    nix_link 'wayland-scanner^bin' wayland-scanner
    export PATH="$PWD/system/wayland-scanner-bin/bin:$PATH"
fi

# Wayland protocol code
sed -e 's/@WAYLAND_VERSION_MAJOR@/1/' -e 's/@WAYLAND_VERSION_MINOR@/26/' \
    -e 's/@WAYLAND_VERSION_MICRO@/0/' -e 's/@WAYLAND_VERSION@/1.26.0/' \
    wayland/src/wayland-version.h.in > generated/wayland-version.h
for protocol in glfw/deps/wayland/*.xml; do
    name=$(basename "$protocol" .xml)
    wayland-scanner client-header "$protocol" "generated/$name-client-protocol.h"
    wayland-scanner private-code  "$protocol" "generated/$name-client-protocol-code.h"
done

compile_library() { # name, then compiler arguments and sources (without spaces)
    local name=$1 root=$PWD objects flags=() sources=(); shift
    [ -z "$only" ] || [ "$only" = "$name" ] || return 0
    for argument in "$@"; do
        case $argument in *.c|*.cpp) sources+=("$argument");; *) flags+=("$argument");; esac
    done
    objects=$(mktemp -d)
    (cd "$objects" && printf '%s\n' "${sources[@]}" | xargs -P "$(nproc)" -I{} gcc -c -O2 -fPIC "${flags[@]}" {})
    rm -f "$root/lib/lib$name.a"
    ar rcs "$root/lib/lib$name.a" "$objects"/*.o
    rm -r "$objects"
    echo "vendor/lib/lib$name.a"
}

v=$PWD
g=$v/glfw/src
compile_library glfw -std=c99 -D_DEFAULT_SOURCE -D_GLFW_WAYLAND -DHAVE_MEMFD_CREATE \
    -I$v/glfw/include -I$g -I$v/generated -I$v/wayland/src -I$v/wayland/cursor -I$v/wayland/egl \
    -I$v/libxkbcommon/include -I$v/vulkan-headers/include \
    $g/{context,init,input,monitor,platform,vulkan,window,egl_context,osmesa_context}.c \
    $g/null_{init,monitor,window,joystick}.c $g/posix_{module,time,thread,poll}.c \
    $g/wl_{init,monitor,window}.c $g/linux_joystick.c

# The search path covers the usual distributions plus NixOS (/run/opengl-driver).
l=$v/vulkan-loader/loader
compile_library vulkan -std=gnu11 -fno-strict-aliasing -D_GNU_SOURCE \
    -DVK_USE_PLATFORM_WAYLAND_KHR -DVK_ENABLE_BETA_EXTENSIONS -DLOADER_ENABLE_LINUX_SORT \
    -DUNKNOWN_FUNCTIONS_UNSUPPORTED -DHAVE_SECURE_GETENV -DHAVE_REALPATH -D_FILE_OFFSET_BITS=64 \
    -DSYSCONFDIR='"/run/opengl-driver/share"' -DEXTRASYSCONFDIR='"/etc"' -DFALLBACK_CONFIG_DIRS='"/etc/xdg"' \
    -DFALLBACK_DATA_DIRS='"/usr/local/share:/usr/share"' \
    -I$v/vulkan-headers/include -I$l -I$l/generated -I$v/wayland/src -I$v/generated \
    $l/{allocation,cJSON,debug_utils,extension_manual,loader_environment,gpa_helper,loader,log}.c \
    $l/{loader_json,physical_device_enumeration,settings,terminator,trampoline}.c \
    $l/{unknown_function_handling,vk_loader_platform,wsi,loader_linux}.c \
    $l/generated/{vk_loader_core_trampolines,vk_loader_wsi}.c

i=$v/imgui
compile_library imgui -std=c++20 -DGLFW_INCLUDE_NONE -fno-exceptions -fno-rtti -fno-threadsafe-statics \
    '-DIMGUI_USER_CONFIG="../../src/imgui_config.h"' -I$i -I$v/glfw/include -I$v/vulkan-headers/include \
    -I$v/wayland/src -I$v/generated $i/imgui.cpp $i/imgui_{draw,tables,widgets}.cpp $i/backends/imgui_impl_{glfw,vulkan}.cpp
