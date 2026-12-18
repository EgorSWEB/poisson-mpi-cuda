#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
suite=${1:-small}
repeats=${REPEATS:-3}
delta=${DELTA:-1e-10}
out="results/${suite}_${LSB_JOBID:-local}_$(date +%Y%m%d_%H%M%S)_$$"
mkdir -p "$out"
py=${PYTHON:-python3}
if ! command -v "$py" >/dev/null; then py=python; fi
launcher=("${MPIEXEC:-mpiexec}")
if [[ -n "${MPIEXEC_ARGS:-}" ]]; then
    read -r -a extra <<< "$MPIEXEC_ARGS"
    launcher+=("${extra[@]}")
fi

mpi_run() {
    local p=$1 t=$2 pe=$3
    shift 3
    local cmd=("${launcher[@]}")
    if [[ -n "${LSB_JOBID:-}" && "${POLUS_BIND:-1}" == 1 ]]; then
        cmd+=(--map-by "slot:PE=$pe" --bind-to core)
    fi
    if ((t>1)) && [[ -n "${LSB_JOBID:-}" && "${POLUS_BIND:-1}" == 1 ]]; then
        cmd+=(-n "$p" bash ./rank_bind.sh "$t")
    else
        cmd+=(-n "$p")
    fi
    OMP_NUM_THREADS="$t" "${cmd[@]}" "$@"
}

export OMP_DYNAMIC=FALSE
export OMP_PROC_BIND=${OMP_PROC_BIND:-false}

cp solver_*.c solver_cuda.cu *.h Makefile run.sh rank_bind.sh results.py job_*.lsf "$out/"
{
    date
    hostname
    uname -a
    if command -v lscpu >/dev/null; then lscpu; fi
    "${CC:-cc}" --version
    "${HOST_COMP:-mpicc}" -show 2>/dev/null || true
    if command -v nvcc >/dev/null; then nvcc --version; fi
    if command -v nvidia-smi >/dev/null; then nvidia-smi -L; fi
    env | sort | grep -E '^(LSB_(JOBID|QUEUE|MCPU_HOSTS|EFFECTIVE_RSRCREQ)|OMP_|CUDA_|MPIEXEC|POLUS_BIND)' || true
    echo "suite=$suite repeats=$repeats delta=$delta"
} > "$out/environment.txt"
printf 'mode,M,N,processes,threads,iterations,seconds,delta,epsilon,step_norm,relative_residual,functional,status,px,py,total_seconds,startup_seconds,setup_seconds,init_seconds,stencil_seconds,dot_seconds,update_seconds,direction_seconds,check_seconds,halo_seconds,collective_seconds,h2d_seconds,d2h_seconds,finish_seconds,solution_norm,device_bytes,device_total_bytes\n' > "$out/raw.csv"
printf 'reference,candidate,points,max_abs,l2,relative_l2\n' > "$out/checks.csv"

run_case() {
    local mode=$1 m=$2 n=$3 p=$4 t=$5 steps=$6 save=$7 rep
    local name="$out/${mode}_${m}_${n}_p${p}_t${t}.csv" line
    local cmd=(env OMP_NUM_THREADS="$t" "./$mode")
    if [[ "$mode" == mpi || "$mode" == hybrid || "$mode" == gpu ]]; then
        cmd=(mpi_run "$p" "$t" 1 "./$mode")
    elif [[ -n "${LSB_JOBID:-}" ]]; then
        cmd=(mpi_run 1 "$t" "$t" "./$mode")
    fi
    for ((rep=1; rep<=repeats; rep++)); do
        if line=$("${cmd[@]}" "$m" "$n" "$delta" "$steps"); then
            printf '%s\n' "$line" >> "$out/raw.csv"
        else
            printf '%s\n' "$line" >&2
            return 1
        fi
    done
    if [[ "$save" == yes ]]; then
        "${cmd[@]}" "$m" "$n" "$delta" "$steps" "$name" > /dev/null
        if [[ "$mode" != seq ]]; then
            "$py" results.py compare "$out/seq_${m}_${n}_p1_t1.csv" "$name" >> "$out/checks.csv"
        fi
    fi
}

case "$suite" in
    small|mac)
        unset BENCH_FIXED
        run_case seq 80 80 1 1 1000000 yes
        run_case omp 80 80 1 4 1000000 yes
        run_case mpi 80 80 2 1 1000000 yes
        run_case hybrid 80 80 2 2 1000000 yes
        if [[ "$suite" == small ]]; then
            run_case gpu 80 80 1 1 1000000 yes
            run_case gpu 80 80 2 1 1000000 yes
        fi
        ;;
    cpu|gpu1|gpu2|capacity_cpu|capacity_gpu)
        export BENCH_FIXED=1
        size=${GRID_SIZE:-16000}
        if [[ "$suite" == capacity_* ]]; then size=${GRID_SIZE:-22600}; fi
        steps=${STEPS:-24}
        echo "size=$size steps=$steps" >> "$out/environment.txt"
        if [[ "$suite" == cpu || "$suite" == capacity_cpu ]]; then
            run_case seq "$size" "$size" 1 1 "$steps" no
            run_case omp "$size" "$size" 1 20 "$steps" no
            run_case mpi "$size" "$size" 20 1 "$steps" no
        else
            p=2
            if [[ "$suite" == gpu1 ]]; then p=1; fi
            run_case gpu "$size" "$size" "$p" 1 "$steps" no
        fi
        ;;
    *) echo "Use small, mac, cpu, gpu1, gpu2, capacity_cpu or capacity_gpu" >&2; exit 1 ;;
esac
"$py" results.py summary "$out/raw.csv" > "$out/summary.csv"
printf 'complete\n' > "$out/COMPLETED"
printf 'Saved: %s\n' "$out"
