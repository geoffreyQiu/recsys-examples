#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run without arguments to build the Triton PyTorch backend, NVE and loader hook.
# To also export and serve: bash run.sh PROJECT.tar.gz [INPUT ...]
# Supply a trusted local archive containing export.sh at its root. It runs in
# the PyTorch container, receives staged input paths in order and writes models/.
set -euo pipefail

torch_image=nvcr.io/nvidia/pytorch:26.11-py3
server_image=nvcr.io/nvidia/tritonserver:26.11-py3
stage=$(mktemp -d /tmp/triton-aoti.XXXXXXXX)
echo "Working directory: $stage"
src=$(cd "$(dirname "${BASH_SOURCE[0]:-run.sh}")" && pwd)
remote=https://raw.githubusercontent.com/geoffreyQiu/recsys-examples/triton-aoti-nve-26.11/examples/triton_aoti_nve
mkdir "$stage/nve_init_hook"
for file in triton-aoti-loader-hooks.patch nve_init_hook/{CMakeLists.txt,nve_init_hook.cu}; do
    if [[ -f "$src/$file" ]]; then
        cp "$src/$file" "$stage/$file"
    else
        curl -fsSL --retry 3 "$remote/$file" -o "$stage/$file"
    fi
done

inputs=()
if (( $# )); then
    mkdir "$stage"/{project,inputs,models}
    tar -xzf "$1" -C "$stage/project"
    shift
    for input in "$@"; do
        dest=inputs/${#inputs[@]}
        cp -RL -- "$input" "$stage/$dest"
        inputs+=("$dest")
    done
fi
cd "$stage"
mkdir logs

# Pin the ABI, headers and build dependencies to the tested release.
fetch_repo() {
    local name=$1 repository=$2 revision=$3
    git init -q "$name"
    git -C "$name" remote add origin "https://github.com/$repository.git"
    git -C "$name" fetch --quiet --depth=1 origin "$revision"
    git -C "$name" checkout -q --detach FETCH_HEAD
    printf '%s %s\n' "$repository" "$(git -C "$name" rev-parse HEAD)" | tee -a logs/revisions.txt
}
fetch_repo pytorch_backend triton-inference-server/pytorch_backend 9a67a26b5254f2223260afb0efaf2a303fe8ddd0
git -C pytorch_backend apply ../triton-aoti-loader-hooks.patch
fetch_repo triton-common triton-inference-server/common 53b818bb1799d6fc1f0de82be8bf93fa1985efbb
fetch_repo triton-core triton-inference-server/core 63a5e4be8209d532e197f58b3a5692fbc063d159
fetch_repo triton-backend triton-inference-server/backend c92e0b518b0f0b8775c300005aa627b37963504e
fetch_repo nve NVIDIA/nv-embedding-cache 33cb5edeb502e8a11551dae2f1972f4785ea2a22
git -C nve submodule update --init --depth 1 --jobs 6 -- \
    third_party/{cuembed,dlpack,googletest,json,nvhashmap,pybind11}

curl -fsSL --retry 3 -o cmake.tar.gz \
    https://github.com/Kitware/CMake/releases/download/v3.31.8/cmake-3.31.8-linux-x86_64.tar.gz
echo '630615d8e98ac33eba7fbe472626dff5c899c85af3c024585ae109166a6909d0  cmake.tar.gz' | sha256sum -c -
tar xzf cmake.tar.gz

gpu=(--gpus "device=${GPU:-0}" --shm-size=2g -w /run/aoti)
build=("${gpu[@]}" --network none --mount "type=bind,src=$stage,dst=/run/aoti"
       --init --rm -d --entrypoint sleep)
dev= srv=
cleanup() {
    for id in "$srv" "$dev"; do
        if [[ -n "$id" ]]; then docker stop -t 5 "$id" >/dev/null 2>&1 || true; fi
    done
}
trap cleanup EXIT
dev=$(docker run "${build[@]}" "$torch_image" infinity)
srv=$(docker run "${build[@]}" "$server_image" infinity)
arch=$(docker exec "$dev" python3 -c 'import torch; print("%d.%d" % torch.cuda.get_device_capability())')
echo "Building for CUDA compute capability $arch. Logs are in $stage/logs"

# Use version-matched development headers with the stock server's libtorch.
docker exec -i "$dev" bash -s <<'HEADERS'
set -euo pipefail
mkdir -p sdk/include sdk/bin
torch_root=$(python3 -c 'import torch; print(torch.__path__[0])')
cp -a "$torch_root/include/." sdk/include/
cp -aL /usr/local/include/torchvision sdk/include/
cp -a /usr/include/rapidjson sdk/include/
cp -a /usr/share/cmake/RapidJSON sdk/
ninja_binary=$(python3 -c 'import ninja, os; print(os.path.join(ninja.BIN_DIR, "ninja"))')
cp -L "$ninja_binary" sdk/bin/ninja
HEADERS

docker exec -i -e CUDA_ARCH_LIST="$arch" "$srv" bash -s >logs/backend.log 2>&1 <<'BACKEND' &
set -euo pipefail
export PATH="$PWD/cmake-3.31.8-linux-x86_64/bin:$PWD/sdk/bin:$PATH"
torch_lib=/opt/tritonserver/backends/pytorch
# The serving image contains the vision runtime soname; the linker also needs the development name.
ln -sfn libtorchvision.so.1 "$torch_lib/libtorchvision.so"
cmake -S pytorch_backend -B build-backend -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  "-DCMAKE_CXX_FLAGS=-I$PWD/sdk/include" \
  "-DRapidJSON_DIR=$PWD/sdk/RapidJSON" \
  "-DFETCHCONTENT_SOURCE_DIR_GOOGLETEST=$PWD/nve/third_party/googletest" \
  "-DFETCHCONTENT_SOURCE_DIR_REPO-COMMON=$PWD/triton-common" \
  "-DFETCHCONTENT_SOURCE_DIR_REPO-CORE=$PWD/triton-core" \
  "-DFETCHCONTENT_SOURCE_DIR_REPO-BACKEND=$PWD/triton-backend" \
  "-DTRITON_PYTORCH_INCLUDE_PATHS=$PWD/sdk/include;$PWD/sdk/include/torch/csrc/api/include" \
  "-DTRITON_PYTORCH_LIB_PATHS=$torch_lib" \
  -DTRITON_PYTORCH_ENABLE_TORCHVISION=ON -DTRITON_PYTORCH_ENABLE_TORCHTRT=ON
cmake --build build-backend --parallel "${BUILD_JOBS:-5}" --target triton-pytorch-backend
install -D build-backend/libtriton_pytorch.so runtime/backends/pytorch/libtriton_pytorch.so
BACKEND
backend_pid=$!

docker exec -i -e NVE_SM_VERSION="${arch/./}" "$dev" bash -s >logs/nve.log 2>&1 <<'NVE' || { tail -60 logs/nve.log; exit 1; }
set -euo pipefail
cmake -S nve -B build-nve -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DNVE_SM_VERSION="${NVE_SM_VERSION:?}" -DNVE_ORIGIN_RPATH=ON \
  -DNVE_DISABLE_TESTS_AND_SAMPLES=ON -DNVE_DISABLE_MPI=ON \
  -DNVE_WITH_LIBNUMA=OFF -DNVE_WITH_LIBHWLOC=OFF -DNVE_OPTIMIZE_BIN_SIZE=ON \
  -DNVE_FEATURES="nvhm_plugin ht_key_64 ht_part_fnv1a ht_kernel_8 ht_kernel_16"
cmake --build build-nve --parallel "${BUILD_JOBS:-8}" --target nve nve-plugin-nvhm nve-torch-ops
mkdir -p python/pynve
cp -r nve/python/pynve/torch nve/python/pynve/__init__.py python/pynve/
cp build-nve/lib/*.so python/pynve/
python3 - <<'VERSION'
from pathlib import Path
version = Path("nve/version.txt").read_text().strip()
info = tuple(map(int, version.split(".")))
Path("python/pynve/_version.py").write_text(f"__version__ = {version!r}\n__version_info__ = {info!r}\n")
VERSION
NVE
wait "$backend_pid" || { tail -60 logs/backend.log; exit 1; }

docker exec -i -e NVE_SM_VERSION="${arch/./}" "$dev" bash -s <<'HOOK'
set -euo pipefail
torch_prefix=$(python3 -c 'import torch; print(torch.utils.cmake_prefix_path)')
cmake -S nve_init_hook -B build-hook -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  -DCMAKE_PREFIX_PATH="$torch_prefix" -DCMAKE_INSTALL_PREFIX="$PWD/hook" \
  -DCMAKE_CUDA_ARCHITECTURES="${NVE_SM_VERSION:?}" \
  -DPYTORCH_BACKEND_ROOT="$PWD/pytorch_backend" \
  -DNVE_ROOT="$PWD/nve" -DNVE_LIB_DIR="$PWD/python/pynve"
cmake --build build-hook --parallel "${BUILD_JOBS:-1}"
cmake --install build-hook
HOOK

if [[ ! -d project ]]; then
    echo "Build complete. Outputs are in $stage/{runtime,python,hook}"
    exit 0
fi

# Only the network-isolated development container runs the local exporter.
docker exec "$dev" bash -ec '
    export PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}"
    export LD_LIBRARY_PATH="$PWD/python/pynve:${LD_LIBRARY_PATH:-}"
    exec bash project/export.sh "$@"
' export "${inputs[@]}" 2>&1 | tee logs/export.log
cleanup
trap - EXIT

# Only mount serving artifacts. Bind Triton's ports to loopback.
mounts=()
for dir in runtime python hook models; do
    mounts+=(--mount "type=bind,src=$stage/$dir,dst=/run/aoti/$dir,readonly")
done
echo "Serving $stage/models on localhost. Press Ctrl-C to stop Triton."
exec docker run --rm "${gpu[@]}" "${mounts[@]}" -p 127.0.0.1:8000-8002:8000-8002 \
    --entrypoint bash "$server_image" -ec '
    export LD_LIBRARY_PATH="$PWD/python/pynve:/opt/tritonserver/backends/pytorch:${LD_LIBRARY_PATH:-}"
    exec /opt/tritonserver/bin/tritonserver \
        --backend-directory="$PWD/runtime/backends" --model-repository="$PWD/models"
'
