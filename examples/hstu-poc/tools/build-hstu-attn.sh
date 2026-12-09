#!/bin/bash
# Reduced FBGEMM HSTU attention build for the POC (study doc §14.6):
# sm_90a only, forward only, BF16, head dims 128 and 256, causal/context/target masks (no local, arbitrary, RAB, FP8).
# Builds in node-local /tmp to spare Lustre metadata, then copies the .so next to the Python package:
#   repos/FBGEMM/fbgemm_gpu/experimental/hstu/hstu/fbgemm_gpu_experimental_hstu.so   (PYTHONPATH=.../experimental/hstu)
# Run inside the pytorch-26.07 container on a compute node, e.g.
#   srun --jobid=<J> --overlap -N1 -n1 --container-image=$D/images/pytorch-26.07.sqsh --container-mounts=$D:$D \
#        hstu-kv-rdma/tools/build-hstu-attn.sh
set -euo pipefail
TASK=${HPOC_EOS_ROOT:-/lustre/fsw/coreai_devtech_all/junyiq/hstu-kv-rdma}
SRC=$TASK/repos/FBGEMM/fbgemm_gpu/experimental/hstu
W=/tmp/${USER:-u}-hstu-build.$$
trap 'rm -rf "$W"' EXIT
mkdir -p "$W/fbgemm_gpu/experimental" "$W/external"
cp -r "$SRC" "$W/fbgemm_gpu/experimental/hstu"
ln -s "$TASK/repos/cutlass" "$W/external/cutlass"
cd "$W/fbgemm_gpu/experimental/hstu"
export HSTU_ARCH_LIST="9.0" HSTU_FORCE_BUILD=TRUE \
  HSTU_DISABLE_BACKWARD=TRUE HSTU_DISABLE_DRAB=TRUE HSTU_DISABLE_RAB=TRUE HSTU_DISABLE_LOCAL=TRUE \
  HSTU_DISABLE_ARBITRARY=TRUE HSTU_DISABLE_FP8=TRUE HSTU_DISABLE_FP16=TRUE \
  HSTU_DISABLE_HDIM32=TRUE HSTU_DISABLE_HDIM64=TRUE HSTU_DISABLE_86OR89=TRUE HSTU_DISABLE_120=TRUE \
  MAX_JOBS=${MAX_JOBS:-48} NVCC_THREADS=${NVCC_THREADS:-4}
export CPLUS_INCLUDE_PATH=${CUDA_HOME:-/usr/local/cuda}/include/cccl${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}   # CUDA 13: cuda/std lives here; nvcc adds it, g++ does not
echo "build in $W: $(nproc) cpus, MAX_JOBS=$MAX_JOBS, nvcc $(nvcc --version | tail -1)"
FULL=$TASK/logs/build/hstu_attn_build_full.log
time python setup.py build_ext --inplace > "$FULL" 2>&1 || { grep -n -E "error|Error" "$FULL" | head -20; exit 1; }
ls -la hstu/*.so
cp -f hstu/fbgemm_gpu_experimental_hstu.so "$SRC/hstu/"
echo "installed: $SRC/hstu/fbgemm_gpu_experimental_hstu.so"
