#!/usr/bin/env bash
#SBATCH --account=coreai_devtech_all
#SBATCH --partition=backfill,batch
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --exclusive
#SBATCH --time=00:20:00
#SBATCH --time-min=00:12:00
#SBATCH --job-name=coreai_devtech_all-hstu.b1sml
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
storage=/lustre/fsw/coreai_devtech_all/junyiq
project="$storage/hstu-kv-rdma"
export DENSE_REFERENCE="$project/work/dense-waits-20261210"
export HPOC_MEASURED_POC="$project/repos/recsys-examples/examples/hstu-poc"
export PHYSICAL_RUN="$PWD/runs/$SLURM_JOB_ID"
mkdir -p "$PWD/runs"
mkdir "$PHYSICAL_RUN"
cp -r "$DENSE_REFERENCE/source" "$PHYSICAL_RUN/source"
python3 patch_kernel.py "$PHYSICAL_RUN/source/attn"
python3 prepare_python.py "$PHYSICAL_RUN/source"
export HPOC_ATTN_BUILD_DIR="$PHYSICAL_RUN/build" MAX_JOBS=4
export PYTHONPATH="$PHYSICAL_RUN/source:$project/repos/FBGEMM/fbgemm_gpu/experimental/hstu"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 NCCL_RMA_DISABLE=1
export HPOC_SPLIT_POST=1 HPOC_GDR=2 HPOC_TILE_RELOAD=0
container=(--container-image="$storage/images/pytorch-26.07.sqsh"
           --container-mounts="$storage:$storage" --container-workdir="$PWD")
scontrol show hostnames "$SLURM_JOB_NODELIST" > "$PHYSICAL_RUN/nodes.txt"
read -r MASTER_ADDR < "$PHYSICAL_RUN/nodes.txt"
export MASTER_ADDR
if [[ -n "${REUSE_WAIT_RUN:-}" ]]; then
    for header in mainloop_fwd_sm90_tma_gmma_ws.hpp hstu_fwd_kernel.h; do
        cmp "$REUSE_WAIT_RUN/source/attn/hstu_hopper/$header" "$PHYSICAL_RUN/source/attn/hstu_hopper/$header"
    done
    mkdir "$PHYSICAL_RUN/build"
    cp "$REUSE_WAIT_RUN/build/hpoc_attn.so" "$PHYSICAL_RUN/build/"
else
    srun -N1 -n1 --ntasks-per-node=1 "${container[@]}" "$storage/run.sh" python -c 'from hstu_poc.attn_ext import attn_ext; attn_ext(True)'
fi
export MASTER_PORT=29531
for WAIT_MODEL in S M L; do
    export WAIT_MODEL
    mkdir "$PHYSICAL_RUN/$WAIT_MODEL"
    for kind in anchor control physical; do
        export HPOC_MASTER_PORT=$MASTER_PORT
        srun --kill-on-bad-exit=1 -N2 -n2 --ntasks-per-node=1 "${container[@]}" "$storage/run.sh" python collect.py "$kind"
        MASTER_PORT=$((MASTER_PORT+1))
    done
done
