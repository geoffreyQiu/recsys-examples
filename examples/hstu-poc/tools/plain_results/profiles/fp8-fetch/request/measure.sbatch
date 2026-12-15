#!/bin/bash
#SBATCH --partition=backfill,batch
#SBATCH --account=coreai_devtech_all
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --exclusive
#SBATCH --time=00:20:00
#SBATCH --job-name=coreai_devtech_all-hstu.gapreq
set -euo pipefail
export GAP_SRC="$SLURM_SUBMIT_DIR"
export GAP_OUT="$GAP_SRC/raw/$SLURM_JOB_ID"
mkdir -p "$GAP_OUT"
cp "$GAP_SRC"/{cases.csv,capture.py,wire_capture.py,step.sh,measure.sbatch} "$GAP_OUT"
export GAP_SRC="$GAP_OUT"
cd /lustre/fsw/coreai_devtech_all/junyiq/hstu-kv-rdma/work/fp8-followup
source common.sh
export FP8_BOUNDARY_BUILD="$PWD/build/boundary" FP8_FOLLOWUP_BUILD="$PWD/build"
export FOLLOWUP_POLICY="$PWD/selection.json" FOLLOWUP_TRANSPORT_POLICY="$PWD/transport-selection.json"
mapfile -t nodes < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
export MASTER_ADDR=${nodes[0]} MASTER_PORT=29758
for phase in plain nodes; do
  for model in S M; do
    srun --kill-on-bad-exit=1 -N2 -n2 --ntasks-per-node=1 "${container[@]}" "$storage/run.sh" bash "$GAP_SRC/step.sh" "$model" "$phase"
    export MASTER_PORT=$((MASTER_PORT+1))
  done
done
