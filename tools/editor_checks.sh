#!/usr/bin/env bash
# Runs the editor with scripted mouse and keyboard events.
set -euo pipefail
. "$(dirname "$0")/common.sh"
build_options="-O1 -g -DDEBUG_BUILD=1 -fsanitize=undefined -fsanitize-trap=undefined" build_program "$root" editor_checks --editor-checks
start_weston
result=0
timeout 40 build/tools_editor_checks --edit --grid 128 > "$out/checks_1.log" 2>&1 || result=1
T2=1 timeout 40 build/tools_editor_checks --edit --grid 128 > "$out/checks_2.log" 2>&1 || result=1
rm -f "$out/checks.scene"
cat "$out"/checks_[12].log | grep -E '^FAILED|fatal|^vulkan' || true
# The last line of each log is only there if it got to the end
for i in 1 2; do grep -q '^0 failures' "$out/checks_$i.log" || result=1; done
echo "$(cat "$out"/checks_[12].log | grep -c '^ok') checks passed$([ $result = 0 ] || echo ', but something FAILED, see build/tools/checks_*.log')"
exit $result
