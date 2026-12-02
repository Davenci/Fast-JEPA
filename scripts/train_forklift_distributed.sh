#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
cd "$FAST_JEPA_ROOT"

# 1. Select the single-node GPU count and share one run directory across all ranks.
nproc_per_node=${NPROC_PER_NODE:-2}
[[ "$nproc_per_node" =~ ^[1-9][0-9]*$ ]] || { echo "NPROC_PER_NODE must be positive" >&2; exit 2; }
arguments=("$@")
output_given=0
for argument in "${arguments[@]}"; do
  if [[ "$argument" == "--output" || "$argument" == --output=* ]]; then output_given=1; fi
done
if [[ "$output_given" == 0 ]]; then
  timestamp=$("$FAST_JEPA_PYTHON" -c 'from datetime import datetime; from zoneinfo import ZoneInfo; print(datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S_%f"))')
  arguments+=(--output "$FAST_JEPA_RUNTIME_ROOT/outputs/forklift/$timestamp")
fi

# 2. Reuse the installed runtime while keeping snapshots free of generated files.
export __EGL_VENDOR_LIBRARY_FILENAMES="$FAST_JEPA_RUNTIME_ROOT/.libs/share/glvnd/egl_vendor.d/10_nvidia.json"
export LD_LIBRARY_PATH="$FAST_JEPA_RUNTIME_ROOT/.libs/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TMPDIR="$FAST_JEPA_RUNTIME_ROOT/.tmp"
export PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$FAST_JEPA_RUNTIME_ROOT/.cache/huggingface"
export XDG_CACHE_HOME="$FAST_JEPA_RUNTIME_ROOT/.cache"
mkdir -p "$TMPDIR" "$HF_HOME"

# 3. Start one training process per GPU; Lightning handles gradient synchronization.
exec "$FAST_JEPA_PYTHON" -m torch.distributed.run \
  --standalone --nnodes=1 --nproc_per_node="$nproc_per_node" \
  examples/train_forklift.py --devices "$nproc_per_node" "${arguments[@]}"
