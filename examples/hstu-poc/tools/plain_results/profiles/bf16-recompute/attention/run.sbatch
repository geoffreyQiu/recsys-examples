#!/bin/bash
#SBATCH --partition=backfill,batch
#SBATCH --account=coreai_devtech_all
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
#SBATCH --time=00:08:00
#SBATCH --job-name=coreai_devtech_all-hstu.recompute.cta
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
root=$PWD
followup=/lustre/fsw/coreai_devtech_all/junyiq/hstu-kv-rdma/work/fp8-followup
source "$followup/common.sh"
export PYTHONPATH="$root:$followup/registers:$PYTHONPATH"
export TRITON_CACHE_DIR="$followup/build/triton-$HOSTNAME"
mkdir -p "data/$SLURM_JOB_ID"
srun --kill-on-bad-exit=1 -N1 -n1 "${container[@]}" "$storage/run.sh" bash "$root/run.sh" "$root"
