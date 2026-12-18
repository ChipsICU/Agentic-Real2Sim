#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/runtime.sh"
mkdir -p "$split_aloha_deps"
export PYTHONPATH="$split_aloha_deps${PYTHONPATH:+:$PYTHONPATH}"
# Isaac already supplies numpy, scipy, Pillow, GLFW, PyOpenGL, USD and Warp.
# Install the additional pinned packages without replacing Isaac's dependencies.
"$isaac_runtime/python.sh" -m pip install --no-deps --upgrade --target "$split_aloha_deps" -r "$package_root/scripts/requirements.txt"
"$isaac_runtime/python.sh" -c 'import mujoco, trimesh, rtree; print("Split Aloha Python dependencies ready")'
