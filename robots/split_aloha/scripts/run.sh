#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/runtime.sh"
if ! "$isaac_runtime/python.sh" -c 'import mujoco, trimesh, rtree' >/dev/null 2>&1; then
    echo "Missing Python dependencies. Run: $package_root/scripts/install_deps.sh" >&2
    exit 1
fi
exec "$isaac_runtime/python.sh" "$package_root/scripts/split_aloha.py" "${@:-view}"
