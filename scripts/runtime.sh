#!/usr/bin/env bash
# Shared local Isaac Sim runtime; independent of the caller's working directory.
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "$repo_root/.env" ]]; then
    source "$repo_root/.env"
fi
isaac_runtime="${ISAAC_SIM_PATH:-$repo_root/.venv-isaac62/runtime}"
if [[ ! -x "$isaac_runtime/python.sh" ]]; then
    echo "Isaac Sim runtime missing: $isaac_runtime. See docs/setup/environment.md." >&2
    exit 1
fi
export PYTHONPATH="$repo_root:$repo_root/.venv-isaac62/deps${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export MPLBACKEND="${MPLBACKEND:-Agg}"
if [[ -z "${VK_DRIVER_FILES:-}" && -z "${VK_ICD_FILENAMES:-}" && -f /etc/vulkan/icd.d/nvidia_icd.json && -f /usr/share/vulkan/icd.d/nvidia_icd.json ]]; then
    export VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json
fi
