#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/runtime.sh"
cd "$repo_root"
exec "$isaac_runtime/python.sh" -u -m envs.close_microwave "$@"
