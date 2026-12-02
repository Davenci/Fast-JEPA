#!/usr/bin/env bash
set -euo pipefail
project_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$project_root"
export PYTHONDONTWRITEBYTECODE=1
exec python3 -m tools.dlc.launch "$@"
