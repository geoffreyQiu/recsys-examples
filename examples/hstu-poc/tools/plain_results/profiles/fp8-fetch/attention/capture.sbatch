#!/bin/bash
#SBATCH --partition=backfill,batch
#SBATCH --account=coreai_devtech_all
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --exclusive
#SBATCH --time=00:20:00
#SBATCH --job-name=coreai_devtech_all-hstu.fp8attention
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
root=$PWD
followup=/lustre/fsw/coreai_devtech_all/junyiq/hstu-kv-rdma/work/fp8-followup
source "$followup/common.sh"
export FP8_BOUNDARY_BUILD="$followup/build/boundary" FP8_FOLLOWUP_BUILD="$followup/build"
export PYTHONPATH="$root:$followup:$PYTHONPATH"
export TRITON_CACHE_DIR="$followup/build/triton-$HOSTNAME"
mapfile -t nodes < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
export PHASE_OUT="$root/data/$SLURM_JOB_ID"
mkdir -p "$PHASE_OUT"
export MASTER_ADDR=${nodes[0]} MASTER_PORT=29775
srun -N1 -n1 --kill-on-bad-exit=1 "${container[@]}" "$storage/run.sh" bash "$root/build.sh" "$root"
for model in S M; do
  for trace in 0 1; do
    export PHASE_CAPTURE=$trace
    srun --kill-on-bad-exit=1 -N2 -n2 --ntasks-per-node=1 "${container[@]}" "$storage/run.sh" python "$root/capture.py" "$model" "$root/manifest.csv" "$PHASE_OUT/$model-$trace.jsonl" --rounds 1 --min-iters 16 --max-iters 24
    export MASTER_PORT=$((MASTER_PORT+1))
  done
done
