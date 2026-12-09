#!/bin/bash
# Build NCCL's bundled DOCA GPUNetIO (BSD-3, src/transport/net_ib/gdaki/doca-gpunetio) as a standalone shared
# library for the POC's raw GDAKI transport (P2b), with NCCL's own flags (CUDA/ibverbs/mlx5 loaded by dlopen).
# Run inside the pytorch container:  tools/build-doca.sh  ->  repos/recsys-examples/examples/hstu-poc/build/doca/
set -euo pipefail
TASK=$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)
DOCA=/lustre/fsw/coreai_devtech_all/junyiq/src/nccl/src/transport/net_ib/gdaki/doca-gpunetio
OUT=${HPOC_DOCA_LIB:-$TASK/build/doca}
W=/tmp/${USER:-u}-doca-build.$$
trap 'rm -rf "$W"' EXIT
mkdir -p "$W" "$OUT"
SRCS="doca_verbs_qp.cpp doca_verbs_cq.cpp doca_verbs_device_attr.cpp doca_verbs_umem.cpp doca_verbs_srq.cpp doca_verbs_uar.cpp
doca_verbs_dev.cpp doca_gpunetio.cpp doca_gpunetio_log.cpp doca_gpunetio_high_level.cpp doca_gpunetio_cuda_wrapper.cpp
doca_verbs_mlx5dv_wrapper.cpp doca_verbs_ibv_wrapper.cpp doca_gpunetio_gdrcopy.cpp doca_gpunetio_signal_map.cpp
doca_verbs_utils.cpp doca_gpunetio_sdk_wrapper.cpp doca_verbs_dev_sdk_wrapper.cpp doca_verbs_umem_sdk_wrapper.cpp
doca_verbs_uar_sdk_wrapper.cpp doca_verbs_cq_sdk_wrapper.cpp doca_verbs_qp_sdk_wrapper.cpp"
FLAGS="-O2 -fPIC -std=c++17 -I${CUDA_HOME:-/usr/local/cuda}/include -DDOCA_GPUNETIO_USE_CUDA_WRAPPER -DDOCA_VERBS_USE_NET_WRAPPER -I$DOCA/include -I$DOCA/include/host -I$DOCA/include/common -I$DOCA/src"
pids=(); for s in $SRCS; do g++ $FLAGS -c "$DOCA/src/$s" -o "$W/${s%.cpp}.o" & pids+=($!); done
for p in "${pids[@]}"; do wait "$p" || { echo "compile failed"; exit 1; }; done
g++ -shared -o "$OUT/libhpoc_doca.so" "$W"/*.o -ldl -lpthread
ls -la "$OUT/libhpoc_doca.so"
nm -D --defined-only "$OUT/libhpoc_doca.so" | grep -c ' T doca_'
