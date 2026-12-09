#!/bin/bash
#SBATCH --nodes=2
#SBATCH --exclusive
#SBATCH --time=00:40:00
#SBATCH --job-name=hstu-roofline
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit from examples/hstu-poc}"
model=${1:?Pass S, M or L}
case "$model" in
    S|M) phases=(regular reference) ;;
    L) phases=(regular b32 extended reference) ;;
    *) echo "Expected S, M or L" >&2; exit 2 ;;
esac
out=${ROOFLINE_OUTPUT:-$PWD/outputs/roofline}/$SLURM_JOB_ID
mkdir -p "$(dirname "$out")"
mkdir "$out"
mapfile -t nodes < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
export MASTER_ADDR=${nodes[0]} MASTER_PORT=${MASTER_PORT:-29511}
export HPOC_SPLIT_POST=1 HPOC_GDR=2 OMP_NUM_THREADS=16 PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
runtime=()
if [[ -n ${ROOFLINE_IMAGE:-} ]]; then
    runtime+=(--container-image="$ROOFLINE_IMAGE" --container-workdir="$PWD")
fi
if [[ -n ${ROOFLINE_MOUNTS:-} ]]; then runtime+=(--container-mounts="$ROOFLINE_MOUNTS"); fi
wrapper=()
if [[ -n ${ROOFLINE_WRAPPER:-} ]]; then wrapper+=("$ROOFLINE_WRAPPER"); fi
for phase in "${phases[@]}"; do
    ranks=(-N2 -n2 --ntasks-per-node=1 -w "${nodes[0]},${nodes[1]}")
    if [[ $phase == reference ]]; then ranks=(-N1 -n1 -w "${nodes[0]}"); fi
    srun --kill-on-bad-exit=1 "${ranks[@]}" "${runtime[@]}" "${wrapper[@]}" \
        python tools/roofline/measure.py "$model" "$phase" "$out"
done
