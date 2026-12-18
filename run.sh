#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
suite=${1:-small}
repeats=${REPEATS:-3}
delta=${DELTA:-1e-10}
out="results/${suite}_${LSB_JOBID:-mac}_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$out"
cp solver_seq.c solver_mpi.c Makefile run.sh job_small.lsf job_table.lsf "$out/"
{
    date
    hostname
    uname -a
    "${CC:-cc}" --version
    "${MPICC:-mpicc}" -show 2>/dev/null || "${MPICC:-mpicc}" --showme 2>/dev/null || true
    env | sort | grep -E '^(LSB_|MPI|OMPI_|I_MPI_)' || true
    if command -v sha256sum >/dev/null; then sha256sum solver_seq.c solver_mpi.c seq mpi
    else shasum -a 256 solver_seq.c solver_mpi.c seq mpi; fi
    echo "suite=$suite repeats=$repeats delta=$delta"
} > "$out/environment.txt"
printf 'mode,M,N,processes,iterations,seconds,setup_seconds,delta,epsilon,step_norm,relative_residual,functional,status,px,py\n' > "$out/raw.csv"
run_case() {
    local mode=$1 m=$2 n=$3 processes=$4 save=$5 line
    if [[ "$mode" == seq ]]; then
        ./seq "$m" "$n" "$delta" 1000000 > /dev/null
        for ((rep=1; rep<=repeats; rep++)); do
            line=$(./seq "$m" "$n" "$delta" 1000000)
            printf '%s,1,1\n' "$line" >> "$out/raw.csv"
        done
        if [[ "$save" == yes ]]; then ./seq "$m" "$n" "$delta" 1000000 "$out/seq_${m}_${n}.csv" > /dev/null; fi
    else
        "${MPIEXEC:-mpiexec}" ${MPIEXEC_ARGS:-} -n "$processes" ./mpi "$m" "$n" "$delta" 1000000 > /dev/null
        for ((rep=1; rep<=repeats; rep++)); do
            "${MPIEXEC:-mpiexec}" ${MPIEXEC_ARGS:-} -n "$processes" ./mpi "$m" "$n" "$delta" 1000000 >> "$out/raw.csv"
        done
        if [[ "$save" == yes ]]; then
            "${MPIEXEC:-mpiexec}" ${MPIEXEC_ARGS:-} -n "$processes" ./mpi "$m" "$n" "$delta" 1000000 "$out/mpi_${m}_${n}_p${processes}.csv" > /dev/null
        fi
    fi
}
if [[ "$suite" == small ]]; then
    run_case seq 80 80 1 yes
    for p in 1 2 4; do run_case mpi 80 80 "$p" yes; done
elif [[ "$suite" == table ]]; then
    run_case seq 400 600 1 yes
    for p in 1 2 4 8 16; do
        save=no; if [[ "$p" == 16 ]]; then save=yes; fi
        run_case mpi 400 600 "$p" "$save"
    done
    run_case seq 800 1200 1 yes
    for p in 1 4 8 16 32; do
        save=no; if [[ "$p" == 32 ]]; then save=yes; fi
        run_case mpi 800 1200 "$p" "$save"
    done
else
    echo "Use small or table" >&2; exit 1
fi
printf 'complete\n' > "$out/COMPLETED"
printf 'Saved: %s\n' "$out"
