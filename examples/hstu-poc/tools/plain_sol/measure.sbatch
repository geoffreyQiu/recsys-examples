#!/bin/bash
#SBATCH --account=coreai_devtech_all
#SBATCH --partition=backfill,batch
#SBATCH --nodes=2
#SBATCH --exclusive
#SBATCH --time=01:10:00
#SBATCH --job-name=coreai_devtech_all-hstu.plain-sol
set -euo pipefail
D=/lustre/fsw/coreai_devtech_all/junyiq
export SOL_STUDY=${SOL_STUDY:-${SLURM_SUBMIT_DIR:?Submit from the isolated campaign directory}}
export SOL_POC=$D/hstu-kv-rdma/work/serving_t4s_20261204
export HPOC_BUILD_DIR=$SOL_POC/build/transport HPOC_ATTN_BUILD_DIR=$SOL_POC/build/attention
export HPOC_DOCA_LIB=$D/hstu-kv-rdma/repos/recsys-examples/examples/hstu-poc/build/doca
export HPOC_SPLIT_POST=1 HPOC_GDR=2 OMP_NUM_THREADS=16 PYTHONUNBUFFERED=1
export PYTHONPATH=$SOL_POC:$D/hstu-kv-rdma/repos/FBGEMM/fbgemm_gpu/experimental/hstu
mapfile -t nodes < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
export MASTER_ADDR=${nodes[0]}
cd "$SOL_STUDY"
mkdir -p profiles measurements
echo "job $SLURM_JOB_ID on $SLURM_JOB_NODELIST"
for phase in "${@:-confirm1}"; do
  modes=(verbs.t4s.tile reference)
  if [[ $phase == confirm1 || $phase == kernels ]]; then modes=(reference verbs.t4s.tile); fi
  for mode in "${modes[@]}"; do
    node_args=(-N1 -n1 -w "${nodes[0]}")
    if [[ $mode == verbs.t4s.tile ]]; then node_args=(-N2 -n2 --ntasks-per-node=1); fi
    srun --overlap --kill-on-bad-exit=1 "${node_args[@]}" --container-image="$D/images/pytorch-26.07.sqsh" --container-mounts="$D:$D" --container-workdir="$SOL_STUDY" "$D/run.sh" bash "$SOL_STUDY/step.sh" "$mode" "$phase"
  done
done
