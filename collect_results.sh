#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
shopt -s nullglob
logs=(*.*.out *.*.err)
inputs=()
two_nodes=()
for marker in results/*/COMPLETED; do
    case "$marker" in
        results/two_nodes_*) two_nodes+=("${marker%/*}/raw.csv") ;;
        *) inputs+=("${marker%/*}/raw.csv") ;;
    esac
done
if ((! ${#inputs[@]} && ! ${#two_nodes[@]})); then
    echo "No completed runs in results/" >&2
    exit 1
fi
py=${PYTHON:-python3}
if ! command -v "$py" >/dev/null; then py=python; fi
reports=()
if ((${#inputs[@]})); then
    "$py" results.py summary "${inputs[@]}" > summary.csv
    reports+=(summary.csv)
fi
if ((${#two_nodes[@]})); then
    "$py" results.py summary "${two_nodes[@]}" > summary_two_nodes.csv
    reports+=(summary_two_nodes.csv)
fi
archive="stage3_results_$(date +%Y%m%d_%H%M%S).tar.gz"
tar -czf "$archive" results solver_* Makefile *.sh results.py job_*.lsf "${reports[@]}" ${logs[@]+"${logs[@]}"}
printf 'Send this archive: %s\n' "$archive"
