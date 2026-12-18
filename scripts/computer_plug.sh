#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/runtime.sh"
cd "$repo_root"
if [[ "${1:-}" == "build" ]]; then
    shift
    exec "$isaac_runtime/python.sh" -u -m envs.computer_plug.build "$@"
fi
exec "$isaac_runtime/python.sh" -u -m envs.computer_plug "$@"
