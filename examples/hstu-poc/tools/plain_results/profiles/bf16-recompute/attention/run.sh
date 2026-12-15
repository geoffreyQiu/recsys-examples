#!/bin/bash
set -euo pipefail
cd "$1"
python prepare.py "$PWD/build"
for kind in detail sparse; do
  pids=()
  for dir in build/"$kind"*; do ninja -C "$dir" -j3 >"$dir/build.log" 2>&1 & pids+=("$!");done
  for pid in "${pids[@]}"; do wait "$pid" || { tail -c 4000 build/"$kind"*/build.log; exit 1; };done
done
python capture.py "$PWD/data/$SLURM_JOB_ID"
