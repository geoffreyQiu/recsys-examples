#!/bin/bash
set -euo pipefail
cd "$1"
for dir in build/*; do
  ninja -C "$dir" -j3 > "$dir/build.log" 2>&1 &
done
for pid in $(jobs -p); do wait "$pid" || { tail -35 build/*/build.log; exit 2; }; done
