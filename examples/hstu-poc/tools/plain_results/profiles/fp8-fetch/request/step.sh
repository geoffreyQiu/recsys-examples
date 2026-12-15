#!/bin/bash
set -euo pipefail
model=$1
phase=$2
prefix="$GAP_OUT/$model-$phase"
if [[ $phase == nodes ]]; then
  export GAP_NSYS=1
fi
args=(python "$GAP_SRC/capture.py" "$model" "$GAP_SRC/cases.csv" "$prefix.jsonl" --rounds 1 --mode verbs.t4s.tile --min-iters 48 --max-iters 48)
if [[ $phase == nodes && $SLURM_PROCID == 0 ]]; then
  nsys profile --force-overwrite=true --sample=none --cpuctxsw=none --trace=cuda,nvtx --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop --output="$prefix" "${args[@]}"
  nsys export --force-overwrite=true --type=sqlite --output="$prefix.sqlite" "$prefix.nsys-rep"
else
  "${args[@]}"
  if [[ $phase == plain ]]; then
    export GAP_CUDA_EVENTS=1
    python "$GAP_SRC/capture.py" "$model" "$GAP_SRC/cases.csv" "$GAP_OUT/$model-events.jsonl" --rounds 1 --mode verbs.t4s.tile --min-iters 48 --max-iters 48
  fi
fi
if [[ $phase == nodes ]]; then
  export GAP_NSYS=0
  export MASTER_PORT=$((MASTER_PORT+30))
  python "$GAP_SRC/wire_capture.py" "$model" "$GAP_SRC/cases.csv" "$GAP_OUT/$model-wire.jsonl" --rounds 1 --mode verbs.t4s.tile --min-iters 24 --max-iters 24
fi
