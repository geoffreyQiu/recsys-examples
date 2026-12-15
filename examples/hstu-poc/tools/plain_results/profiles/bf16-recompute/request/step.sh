#!/bin/bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0
for phase in plain brackets nodes; do
    for model in S M; do
        prefix="$REC_OUT/$model-$phase"
        args=(python "$REC_OUT/capture.py" "$model" "$phase" "$prefix.jsonl")
        if [[ $phase == nodes ]]; then
            nsys profile --force-overwrite=true --sample=none --cpuctxsw=none --trace=cuda,nvtx --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop --output="$prefix" "${args[@]}"
            nsys export --force-overwrite=true --type=sqlite --output="$prefix.sqlite" "$prefix.nsys-rep"
        else
            "${args[@]}"
        fi
    done
done
