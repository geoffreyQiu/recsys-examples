#!/bin/bash
set -euo pipefail
mode=$1
phase=$2
if [[ $phase == *kernels && $SLURM_PROCID == 0 ]]; then
 prefix="$SOL_STUDY/profiles/$mode"
 if [[ $phase == order-kernels ]]; then prefix="$SOL_STUDY/profiles/order-$mode"; fi
 if [[ $phase == rest-kernels ]]; then prefix="$SOL_STUDY/profiles/rest-$mode"; fi
 if [[ $phase == fine-kernels ]]; then prefix="$SOL_STUDY/profiles/fine-$mode"; fi
 command -v nsys
 nsys profile --force-overwrite=true --sample=none --cpuctxsw=none --trace=cuda,nvtx --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop --output="$prefix" python campaign.py "$mode" "$phase"
 nsys export --force-overwrite=true --type=sqlite --output="$prefix.sqlite" "$prefix.nsys-rep"
elif [[ $phase == grid && $mode == verbs.t4s.tile ]]; then
 python campaign.py "$mode" "$phase"
 python matched.py
elif [[ $phase == grid && $mode == reference ]]; then
 python campaign.py "$mode" "$phase"
 python campaign.py "$mode" fine
 bash step.sh "$mode" fine-kernels
 MAX_JOBS=4 python ideal.py fine
 bash step.sh "$mode" rest-kernels
 python campaign.py "$mode" order-extra
 bash step.sh "$mode" order-kernels
 MAX_JOBS=4 python ideal.py order
elif [[ $phase == confirm2 && $mode == reference ]]; then
 python campaign.py "$mode" "$phase"
 MAX_JOBS=4 python ideal.py focus
else
 python campaign.py "$mode" "$phase"
fi
if [[ $phase == rest-kernels && $mode == verbs.t4s.tile ]]; then
 python paired_order.py
fi
if [[ $phase == order-kernels && $mode == verbs.t4s.tile ]]; then
 mkdir -p "$SOL_STUDY/order_profiles"
 if [[ $SLURM_PROCID == 0 ]]; then
  prefix="$SOL_STUDY/order_profiles/order"
  nsys profile --force-overwrite=true --sample=none --cpuctxsw=none --trace=cuda,nvtx --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop --output="$prefix" python order_profile.py
  nsys export --force-overwrite=true --type=sqlite --output="$prefix.sqlite" "$prefix.nsys-rep"
 else
  python order_profile.py
 fi
fi
