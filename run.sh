#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
suite=${1:-small}
repeats=${REPEATS:-3}
delta=${DELTA:-1e-10}
out="results/${suite}_${LSB_JOBID:-local}_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$out"
export OMP_DYNAMIC=FALSE
export OMP_PLACES=cores
export OMP_PROC_BIND=spread
cp solver.c Makefile run.sh job_small.lsf job_table.lsf "$out/"
{
    hostname
    date -Is
    uname -a
    lscpu
    "${CC:-gcc}" --version
    env | sort | grep -E '^(OMP_|LSB_)' || true
    sha256sum solver.c seq omp
    echo "suite=$suite repeats=$repeats delta=$delta"
} > "$out/environment.txt"
printf 'mode,M,N,threads,iterations,seconds,setup_seconds,delta,epsilon,step_norm,relative_residual,functional,status
' > "$out/raw.csv"
run_case() {
    local mode=$1 m=$2 n=$3 t=$4
    export OMP_NUM_THREADS=$t
    ./$mode "$m" "$n" "$delta" 1000000 > /dev/null
    for ((rep=1; rep<=repeats; rep++)); do
        ./$mode "$m" "$n" "$delta" 1000000 >> "$out/raw.csv"
    done
}
if [[ "$suite" == small ]]; then
    for m in 20 40 80; do
        run_case seq "$m" "$m" 1
        ./seq "$m" "$m" "$delta" 1000000 "$out/solution_${m}.csv" > /dev/null
    done
    for t in 1 4 16; do
        run_case omp 80 80 "$t"
        OMP_NUM_THREADS=$t ./omp 80 80 "$delta" 1000000 "$out/solution_omp_80_${t}.csv" > /dev/null
    done
else
    run_case seq 400 600 1
    for t in 1 2 4 8 16; do run_case omp 400 600 "$t"; done
    run_case seq 800 1200 1
    for t in 1 4 8 16 32; do run_case omp 800 1200 "$t"; done
    ./seq 800 1200 "$delta" 1000000 "$out/solution_800.csv" > /dev/null
fi
printf 'complete\n' > "$out/COMPLETED"
printf 'Saved: %s\n' "$out"
