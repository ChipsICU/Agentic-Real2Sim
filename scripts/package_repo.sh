#!/usr/bin/env bash
# Export committed source/assets plus the requested real and replay data.
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

if [[ -n "$(git status --porcelain --untracked-files=normal)" ]]; then
    echo "Commit repository changes before packaging; source files come from HEAD." >&2
    exit 1
fi

revision="$(git rev-parse --short=12 HEAD)"
output="${1:-$repo_root/../Agentic-Real2Sim-$revision.zip}"
mkdir -p -- "$(dirname -- "$output")"
output="$(cd -- "$(dirname -- "$output")" && pwd)/$(basename -- "$output")"
if [[ -e "$output" || -e "$output.sha256" ]]; then
    echo "Output already exists: $output (or its SHA256 file). Choose another path." >&2
    exit 1
fi

for data_dir in data/real data/replays; do
    if [[ ! -d "$data_dir" ]]; then
        echo "Required data directory is missing: $data_dir" >&2
        exit 1
    fi
done

# Remove incomplete output if archiving or checksum generation fails.
trap 'rm -f -- "$output" "$output.sha256"' ERR
git archive --format=zip --prefix=Agentic-Real2Sim/ --output="$output" HEAD
python3 "$repo_root/scripts/package_data.py" "$output"
(
    cd -- "$(dirname -- "$output")"
    sha256sum -- "$(basename -- "$output")" > "$(basename -- "$output").sha256"
)
trap - ERR
echo "Created: $output"
echo "SHA256:  $output.sha256"
