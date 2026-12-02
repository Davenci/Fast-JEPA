#!/usr/bin/env bash
set -euo pipefail
project_root=$(cd "$(dirname "$0")/.." && pwd)
cd "$project_root"
export TMPDIR="$project_root/.tmp"
export PIP_CACHE_DIR="$project_root/.cache/pip"
export UV_CACHE_DIR="$project_root/.cache/uv"
export UV_LINK_MODE=hardlink
export UV_HTTP_TIMEOUT=30
export PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$project_root/.cache"
export HF_HOME="$project_root/.cache/huggingface"
export MPLCONFIGDIR="$project_root/.cache/matplotlib"
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR" "$UV_CACHE_DIR" "$project_root/logs"

# 1. Reuse the development image's exact PyTorch/CUDA build without altering it.
python3.10 - <<'PY'
import sys
import torch
import torchvision
assert sys.version_info[:2] == (3, 10), sys.version
assert torch.__version__ == "2.7.1+cu128", torch.__version__
assert torchvision.__version__ == "0.22.1+cu128", torchvision.__version__
assert torch.version.cuda == "12.8", torch.version.cuda
PY
if [[ ! -x .venv/bin/python ]]; then
  python3.10 -m venv --system-site-packages .venv
fi
export PATH="$project_root/.venv/bin:$PATH"

# 2. Install all remaining official pins inside the project virtual environment.
.venv/bin/python -m pip install --index-url https://mirrors.aliyun.com/pypi/simple uv==0.13.10
.venv/bin/uv pip install --python .venv/bin/python --index-url https://mirrors.aliyun.com/pypi/simple swig==4.4.1 wheel==0.48.0 setuptools==84.0.0
.venv/bin/python - <<'PY'
from importlib import metadata
from pathlib import Path
remaining = []
for line in Path("requirements-blackwell.lock").read_text().splitlines():
    name, version = line.split("==", 1)
    try:
        installed = metadata.version(name)
    except metadata.PackageNotFoundError:
        installed = None
    if installed != version:
        remaining.append(line)
Path(".cache/install-lock-local.txt").write_text("\n".join(remaining) + "\n")
PY
.venv/bin/uv pip install --python .venv/bin/python --index-url https://mirrors.aliyun.com/pypi/simple --no-deps -r .cache/install-lock-local.txt

# 3. Keep small runtime dependencies in the shared venv, not only on the DSW host.
# DLC containers share this CPFS venv but do not inherit packages installed globally on DSW.
.venv/bin/uv pip install --python .venv/bin/python --index-url https://mirrors.aliyun.com/pypi/simple --no-deps --reinstall \
  mpmath==1.3.0 pillow==11.3.0 psutil==7.2.2 six==1.17.0 sympy==1.14.0

# 4. Install the pinned MLflow client and its complete dependency overlay.
.venv/bin/uv pip install --python .venv/bin/python --index-url https://mirrors.aliyun.com/pypi/simple --no-deps -r requirements-forklift-mlflow.lock
.venv/bin/python -c 'import mlflow; print("MLflow client:", mlflow.__version__)'

# 5. Add video decoding, local cache integration and verification tools.
.venv/bin/uv pip install --python .venv/bin/python --index-url https://mirrors.aliyun.com/pypi/simple -r requirements-forklift-extra.lock -c requirements-blackwell.lock
.venv/bin/uv pip install --python .venv/bin/python --no-deps --no-build-isolation -e rolling_cache
.venv/bin/uv pip install --python .venv/bin/python --index-url https://mirrors.aliyun.com/pypi/simple --no-deps --reinstall pygame==2.6.1 opencv-python==4.13.0.92

# 6. Extract missing graphics libraries locally, then verify CUDA and EGL.
bash tools/install_render_runtime.sh
export LD_LIBRARY_PATH="$project_root/.libs/usr/lib/x86_64-linux-gnu\${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export __EGL_VENDOR_LIBRARY_FILENAMES="$project_root/.libs/share/glvnd/egl_vendor.d/10_nvidia.json"
.venv/bin/python -m pip check
bash scripts/check_environment.sh --gpu
.venv/bin/python -m pip freeze --all > logs/environment-freeze.txt
