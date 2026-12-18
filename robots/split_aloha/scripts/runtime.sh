#!/usr/bin/env bash
# Shared environment for the runner and dependency installer.
package_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
isaac_runtime="${ISAAC_SIM_PATH:-$package_root/../../.venv-isaac62/runtime}"
if [[ ! -x "$isaac_runtime/python.sh" ]]; then
    echo 'Set ISAAC_SIM_PATH to your Isaac Sim 6.2 installation (containing python.sh).' >&2
    exit 1
fi
# The cache can be shared by relocated copies; binary wheels stay out of assets.
split_aloha_deps="${SPLIT_ALOHA_DEPS:-$package_root/../../.venv-isaac62/deps}"
if [[ -d "$split_aloha_deps" ]]; then
    export PYTHONPATH="$split_aloha_deps${PYTHONPATH:+:$PYTHONPATH}"
fi
export PYTHONDONTWRITEBYTECODE=1
if [[ -z "${VK_DRIVER_FILES:-}" && -z "${VK_ICD_FILENAMES:-}" && -f /etc/vulkan/icd.d/nvidia_icd.json && -f /usr/share/vulkan/icd.d/nvidia_icd.json ]]; then
    export VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json
fi
