#!/usr/bin/env bash
# Runs the editor with scripted mouse and keyboard events.
set -euo pipefail
. "$(dirname "$0")/common.sh"
build_options="-O1 -g -DDEBUG_BUILD=1 -fsanitize=undefined -fsanitize-trap=undefined" build_program "$root" editor_checks --editor-checks
start_weston
result=0
# At the same time, they don't share anything
jobs=()
for i in {1..16}; do
    env T$i=1 timeout 40 build/tools_editor_checks --edit --grid 128 > "$out/checks_$i.log" 2>&1 &
    jobs+=($!)
done
for job in "${jobs[@]}"; do wait $job || result=1; done
rm -f "$out/checks.scene"
rmdir captures 2> /dev/null || true # only if it was empty
cat "$out"/checks_{1..16}.log | grep -E '^FAILED|fatal|^vulkan' || true
# The image that the last one saved, read by something else
python3 tools/image_checks.py "$out/checks.png" || result=1
rm -f "$out/checks.png"
# The last line of each log is only there if it got to the end
for i in {1..16}; do grep -q '^0 failures' "$out/checks_$i.log" || result=1; done
echo "$(cat "$out"/checks_{1..16}.log | grep -c '^ok') checks passed$([ $result = 0 ] || echo ', but something FAILED, see build/tools/checks_*.log')"
exit $result
