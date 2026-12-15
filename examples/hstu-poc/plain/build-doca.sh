#!/usr/bin/env bash
# Build the NCCL-bundled GPUNetIO wrapper used by the native RDMA transport.
set -euo pipefail
poc=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
nccl_build=${HPOC_NCCL_HOME:?set HPOC_NCCL_HOME to the NCCL build directory}
doca="$(dirname "$nccl_build")/src/transport/net_ib/gdaki/doca-gpunetio"
out=${HPOC_DOCA_LIB:-"$poc/build/doca"}
mkdir -p "$out"
scratch=$(mktemp -d "$out/.doca-build.XXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
flags=(-O2 -fPIC -std=c++17 "-I${CUDA_HOME:-/usr/local/cuda}/include"
       -DDOCA_GPUNETIO_USE_CUDA_WRAPPER -DDOCA_VERBS_USE_NET_WRAPPER
       "-I$doca/include" "-I$doca/include/host" "-I$doca/include/common" "-I$doca/src")
sources=(doca_verbs_qp.cpp doca_verbs_cq.cpp doca_verbs_device_attr.cpp doca_verbs_umem.cpp doca_verbs_srq.cpp doca_verbs_uar.cpp
doca_verbs_dev.cpp doca_gpunetio.cpp doca_gpunetio_log.cpp doca_gpunetio_high_level.cpp doca_gpunetio_cuda_wrapper.cpp
doca_verbs_mlx5dv_wrapper.cpp doca_verbs_ibv_wrapper.cpp doca_gpunetio_gdrcopy.cpp doca_gpunetio_signal_map.cpp
doca_verbs_utils.cpp doca_gpunetio_sdk_wrapper.cpp doca_verbs_dev_sdk_wrapper.cpp doca_verbs_umem_sdk_wrapper.cpp
doca_verbs_uar_sdk_wrapper.cpp doca_verbs_cq_sdk_wrapper.cpp doca_verbs_qp_sdk_wrapper.cpp)
for file in "${sources[@]}"; do
    "${CXX:-g++}" "${flags[@]}" -c "$doca/src/$file" -o "$scratch/${file%.cpp}.o"
done
"${CXX:-g++}" -shared -o "$scratch/libhpoc_doca.so" "$scratch"/*.o -ldl -lpthread
mv "$scratch/libhpoc_doca.so" "$out/"
