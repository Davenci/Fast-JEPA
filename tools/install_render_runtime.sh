#!/usr/bin/env bash
set -euo pipefail
project_root=$(cd "$(dirname "$0")/.." && pwd)
cd "$project_root"
mkdir -p .cache/apt/lists/partial .cache/apt/cache .cache/system-debs .libs logs/apt
apt_options=(
  -o "Dir::Etc::parts=-"
  -o "Dir::State::Lists=$project_root/.cache/apt/lists"
  -o "Dir::Cache=$project_root/.cache/apt/cache"
  -o "Dir::Log=$project_root/logs/apt"
)
# Download signed Ubuntu packages into the workspace, without installing system packages.
apt-get "${apt_options[@]}" update
cd "$project_root/.cache/system-debs"
apt-get "${apt_options[@]}" download libglx0=1.7.0-1build1 libglvnd0=1.7.0-1build1 libopengl0=1.7.0-1build1
for package in libglx0_1.7.0-1build1_amd64.deb libglvnd0_1.7.0-1build1_amd64.deb libopengl0_1.7.0-1build1_amd64.deb; do
  dpkg-deb -x "$package" "$project_root/.libs"
done

mkdir -p "$project_root/.libs/share/glvnd/egl_vendor.d"
cat > "$project_root/.libs/share/glvnd/egl_vendor.d/10_nvidia.json" <<'JSON'
{
  "file_format_version": "1.0.0",
  "ICD": {
    "library_path": "libEGL_nvidia.so.0"
  }
}
JSON
