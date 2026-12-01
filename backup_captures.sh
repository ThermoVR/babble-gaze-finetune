#!/usr/bin/env bash
# Archive Baballonia calibration captures before the next calibration overwrites them.
# Skips the backup if these exact captures are already archived. Linux twin of backup_captures.ps1.
set -euo pipefail
cd "$(dirname "$0")"
src="${XDG_CONFIG_HOME:-$HOME/.config}/ProjectBabble/ModelData"
shopt -s nullglob
bins=("$src"/*.bin)
[ ${#bins[@]} -gt 0 ] || { echo "No captures found in $src - calibrate in Baballonia first."; exit 1; }

known=$( (find archive -type f -name '*.bin' -exec sha1sum {} + 2>/dev/null || true) | cut -d' ' -f1)
new=()
for b in "${bins[@]}"; do
  grep -qxF "$(sha1sum "$b" | cut -d' ' -f1)" <<<"$known" || new+=("$b")
done
[ ${#new[@]} -gt 0 ] || { echo "Current captures are already backed up - nothing to do."; exit 0; }

dst="archive/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$dst"
cp -p "${new[@]}" "$dst/"  # -p keeps the original file dates
echo "Backed up ${#new[@]} new capture file(s) to $dst"
for b in "${new[@]}"; do echo "  $(basename "$b")  $(date -r "$b" '+%Y-%m-%d %H:%M:%S')"; done
