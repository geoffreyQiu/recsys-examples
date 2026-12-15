#!/bin/bash
#SBATCH --account=coreai_devtech_all
#SBATCH --partition=backfill,batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
#SBATCH --time=00:05:00
#SBATCH --job-name=coreai_devtech_all-hstu.recgraph
set -euo pipefail
dir="$SLURM_SUBMIT_DIR"
export REC_OUT="$dir/raw/$SLURM_JOB_ID"
mkdir -p "$REC_OUT"
cp "$dir"/{capture.py,step.sh,measure.sbatch} "$REC_OUT"
cd /lustre/fsw/coreai_devtech_all/junyiq/hstu-kv-rdma/work/fp8-followup
source registers/env.sh
srun --kill-on-bad-exit=1 -N1 -n1 "${container[@]}" "$storage/run.sh" bash "$REC_OUT/step.sh"
