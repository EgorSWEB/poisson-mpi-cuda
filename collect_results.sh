#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
shopt -s nullglob
logs=(small.*.out small.*.err table.*.out table.*.err)
archive="stage2_results_$(date +%Y%m%d_%H%M%S).tar.gz"
tar -czf "$archive" results solver_seq.c solver_mpi.c Makefile run.sh job_small.lsf job_table.lsf "${logs[@]}"
printf 'Send this archive: %s\n' "$archive"
