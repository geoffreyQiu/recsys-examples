#!/bin/bash
#SBATCH --account=coreai_devtech_all
#SBATCH --partition=backfill,batch
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=00:20:00
#SBATCH --job-name=coreai_devtech_all-hstu.srv-check
set -euo pipefail
D=/lustre/fsw/coreai_devtech_all/junyiq
P=${HPOC_STUDY_ROOT:-"${SLURM_SUBMIT_DIR:?Submit from the HSTU POC directory}"}
cd "$P"
mkdir -p build logs data
export MASTER_ADDR=$(hostname -s)
export HPOC_BUILD_DIR="$P/build/transport" HPOC_ATTN_BUILD_DIR="$P/build/attention"
export HPOC_DOCA_LIB="$D/hstu-kv-rdma/repos/recsys-examples/examples/hstu-poc/build/doca"
export MAX_JOBS=8 OMP_NUM_THREADS=1 HPOC_SMOKE_NAME=single_node_preflight_$SLURM_JOB_ID PYTHONUNBUFFERED=1
args=(--overlap -N1 --kill-on-bad-exit=1 --container-image="$D/images/pytorch-26.07.sqsh" --container-mounts="$D:$D" --container-workdir="$P")
py=("$D/run.sh" env "PYTHONPATH=$P:$D/hstu-kv-rdma/repos/FBGEMM/fbgemm_gpu/experimental/hstu")
srun "${args[@]}" -n1 "${py[@]}" python -c 'from hstu_poc.ext import ext; from hstu_poc.attn_ext import attn_ext; ext(True); attn_ext(True)'
srun "${args[@]}" -n2 "${py[@]}" python -u bench/serving_campaign.py --lane 0 --smoke
