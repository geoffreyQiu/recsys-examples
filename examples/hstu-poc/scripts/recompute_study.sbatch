#!/bin/bash
#SBATCH --account=coreai_devtech_all
#SBATCH --partition=backfill,batch
#SBATCH --nodes=2
#SBATCH --exclusive
#SBATCH --time=04:00:00
#SBATCH --job-name=coreai_devtech_all-hstu.recompute
set -euo pipefail
P=${SLURM_SUBMIT_DIR:?}
D=/lustre/fsw/coreai_devtech_all/junyiq
cd "$P"
mkdir -p logs data_recompute
echo "recompute job=$SLURM_JOB_ID nodes=$SLURM_JOB_NODELIST UTC=$(date -u --iso-8601=seconds)"
for phase in screen confirm; do
    srun --nodes="$SLURM_NNODES" --ntasks="$SLURM_NNODES" --ntasks-per-node=1 --kill-on-bad-exit=1 \
        --container-image="$D/images/pytorch-26.07.sqsh" --container-mounts="$D:$D" --container-workdir="$P" \
        "$D/run.sh" env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "PYTHONPATH=$P:$D/hstu-kv-rdma/repos/FBGEMM/fbgemm_gpu/experimental/hstu" \
        python -u bench/recompute_campaign.py "$phase"
    echo "$phase complete"
done
