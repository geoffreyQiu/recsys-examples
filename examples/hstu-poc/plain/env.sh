# Source from the same environment used for host quantization, graph capture and native compilation.
plain_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
poc_dir=$(dirname "$plain_dir")
# Resolve relative overrides once against the launch directory. Ninja and the
# CUDA loader subsequently use paths from both the source and build directories.
HPOC_PLAIN_CACHE=$(realpath -m -- "${HPOC_PLAIN_CACHE:-$poc_dir/build/plain}") || return 1
HPOC_RUN_OUTPUT=$(realpath -m -- "${HPOC_RUN_OUTPUT:-$poc_dir/build/plain-runs}") || return 1
HPOC_ATTN_BUILD_DIR=$(realpath -m -- "${HPOC_PLAIN_ATTENTION_BUILD:-$HPOC_PLAIN_CACHE/stock-attention}") || return 1
HPOC_BUILD_DIR=$(realpath -m -- "${HPOC_PLAIN_TRANSPORT_BUILD:-$HPOC_PLAIN_CACHE/stock-transport}") || return 1
HPOC_DOCA_LIB=$(realpath -m -- "${HPOC_DOCA_LIB:-$poc_dir/build/doca}") || return 1
if [[ -n ${HPOC_CUTLASS:-} ]]; then HPOC_CUTLASS=$(realpath -m -- "$HPOC_CUTLASS") || return 1; export HPOC_CUTLASS; fi
if [[ -n ${HPOC_NCCL_HOME:-} ]]; then HPOC_NCCL_HOME=$(realpath -m -- "$HPOC_NCCL_HOME") || return 1; export HPOC_NCCL_HOME; fi
export HPOC_PLAIN_CACHE HPOC_RUN_OUTPUT HPOC_ATTN_BUILD_DIR HPOC_BUILD_DIR HPOC_DOCA_LIB
HPOC_FP8_BASE=$(python3 "$plain_dir/prepare.py" --cache "$HPOC_PLAIN_CACHE") || return 1
export HPOC_FP8_BASE
export FP8_CLUSTER_ROOT="$HPOC_PLAIN_CACHE/producers" FP8_CLUSTER_BUILD="$HPOC_PLAIN_CACHE/clusters"
export FP8_PINNED_BUILD="$HPOC_PLAIN_CACHE/pinned" FP8_BOUNDARY_BUILD="$HPOC_PLAIN_CACHE/boundary"
export FP8_FOLLOWUP_BUILD="$HPOC_PLAIN_CACHE/followup"
export FOLLOWUP_POLICY="$plain_dir/fp8/selection.json" FOLLOWUP_TRANSPORT_POLICY="$plain_dir/fp8/transport-selection.json"
export HPOC_SPLIT_POST=1 HPOC_GDR=2 HPOC_RAW_POST=2 HPOC_RAW_PRELAUNCH=1 HPOC_TILE_ROWS=128
export FP8_GROUP=1 FP8_DECODE_THREADS=128 FP8_NQP=4 CUDA_MODULE_LOADING=EAGER
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$plain_dir/fp8:$HPOC_FP8_BASE/bench:$HPOC_FP8_BASE:${PYTHONPATH:-}"
