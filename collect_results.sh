#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
shopt -s nullglob
logs=(*.*.out *.*.err)
inputs=()
for marker in results/*/COMPLETED; do inputs+=("${marker%/*}/raw.csv"); done
if ((! ${#inputs[@]})); then echo "No completed runs in results/" >&2; exit 1; fi
py=${PYTHON:-python3}
if ! command -v "$py" >/dev/null; then py=python; fi
"$py" results.py summary "${inputs[@]}" > summary.csv
reports=(summary.csv)
if ((${#inputs[@]})); then
    "$py" results.py metrics "${inputs[@]}" > metrics.csv
    reports+=(metrics.csv)
fi
archive="stage4_results_$(date +%Y%m%d_%H%M%S).tar.gz"
tar -czf "$archive" results solver_* Makefile *.sh results.py job_*.lsf *.h "${reports[@]}" ${logs[@]+"${logs[@]}"}
printf 'Send this archive: %s\n' "$archive"
