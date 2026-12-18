#!/usr/bin/env bash
# Reproduce a validated fixed physics episode and a four-frame RGB-D smoke render.
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"
output="${1:-data/validation/peg_insertion/reproduction_$(date +%Y%m%d_%H%M%S)}"
if [[ -e "$output" ]]; then
    echo "Output already exists; choose a new directory: $output" >&2
    exit 1
fi
./scripts/python.sh -m unittest discover -s tests
./scripts/python.sh scripts/verify_environment.py
./scripts/peg_insertion.sh --headless --no-cameras --capture-states --fixed-task --seed 123 --output "$output/physics"
./scripts/python.sh -m envs.peg_insertion.expert.validate "$output/physics/episode_0000"
./scripts/python.sh -m envs.peg_insertion.expert.render_episode "$output/physics/episode_0000" --output "$output/render_preview" --end 4
./scripts/python.sh scripts/verify_preview.py "$output/render_preview"
echo "Reproduction passed: $output"
