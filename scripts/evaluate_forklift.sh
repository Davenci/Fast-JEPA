#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
cd "$FAST_JEPA_ROOT"
export __EGL_VENDOR_LIBRARY_FILENAMES="$FAST_JEPA_RUNTIME_ROOT/.libs/share/glvnd/egl_vendor.d/10_nvidia.json"
export LD_LIBRARY_PATH="$FAST_JEPA_RUNTIME_ROOT/.libs/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TMPDIR="$FAST_JEPA_RUNTIME_ROOT/.tmp"
export PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$FAST_JEPA_RUNTIME_ROOT/.cache/huggingface"
export XDG_CACHE_HOME="$FAST_JEPA_RUNTIME_ROOT/.cache"
mkdir -p "$TMPDIR" "$HF_HOME"
exec "$FAST_JEPA_PYTHON" examples/evaluate_forklift.py "$@"
