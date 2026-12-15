#!/usr/bin/env bash
# Run inside the H100 benchmark container on one rank or one rank per each of the two IB nodes.
set -euo pipefail
plain_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$plain_dir/env.sh"
exec "$@"
