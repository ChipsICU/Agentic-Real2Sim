#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/runtime.sh"
mkdir -p "$repo_root/.venv-isaac62/deps"
# Do not replace Isaac's NumPy, USD, SciPy or Warp.
"$isaac_runtime/python.sh" -m pip install --no-deps --upgrade --target "$repo_root/.venv-isaac62/deps" -r "$repo_root/requirements-isaac.txt"
"$isaac_runtime/python.sh" -c 'import mujoco, trimesh, rtree; print("Task dependencies ready:", mujoco.__version__)'
