#!/usr/bin/env bash
# Historical launcher path for the shared native transport build.
set -euo pipefail
export HPOC_NCCL_HOME=${HPOC_NCCL_HOME:-/lustre/fsw/coreai_devtech_all/junyiq/src/nccl/build}
exec bash "$(dirname "$0")/../plain/build-doca.sh" "$@"
