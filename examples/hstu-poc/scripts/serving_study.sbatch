#!/bin/bash
#SBATCH --account=coreai_devtech_all
#SBATCH --partition=backfill,batch
#SBATCH --nodes=2
#SBATCH --exclusive
#SBATCH --time=04:00:00
#SBATCH --job-name=coreai_devtech_all-hstu.serving
set -euo pipefail
D=/lustre/fsw/coreai_devtech_all/junyiq
P=${HPOC_STUDY_ROOT:-"${SLURM_SUBMIT_DIR:?Submit from the HSTU POC directory}"}
cd "$P"
mkdir -p logs data build
export HPOC_BUILD_DIR="$P/build/transport"
export HPOC_ATTN_BUILD_DIR="$P/build/attention"
export HPOC_DOCA_LIB="$D/hstu-kv-rdma/repos/recsys-examples/examples/hstu-poc/build/doca"
export MAX_JOBS=8 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
mapfile -t nodes < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
export MASTER_ADDR="${nodes[0]}"
run_step() {
    local count=$1
    shift
    srun --overlap --nodes="$count" --ntasks="$count" --ntasks-per-node=1 \
        --kill-on-bad-exit=1 --container-image="$D/images/pytorch-26.07.sqsh" --container-mounts="$D:$D" \
        --container-workdir="$P" "$D/run.sh" env "PYTHONPATH=$P:$D/hstu-kv-rdma/repos/FBGEMM/fbgemm_gpu/experimental/hstu" "$@"
}
echo "job=$SLURM_JOB_ID nodes=$SLURM_JOB_NODELIST UTC=$(date -u --iso-8601=seconds)"
run_step 1 python -c 'from hstu_poc.ext import ext; from hstu_poc.attn_ext import attn_ext; ext(True); attn_ext(True)'
echo 'BUILD PASSED'
if [[ ${1:-} == --history ]]; then
    run_step 2 python -u bench/serving_history.py --length "${2:?Supply a history length}"
elif [[ ${1:-} == --dense ]]; then
    run_step 2 python -u bench/serving_dense.py
elif [[ ${1:-} == --refine ]]; then
    run_step 2 python -u bench/serving_refine.py
else
    run_step 2 python -u bench/serving_campaign.py
fi
