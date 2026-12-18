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
        local mapping="slot:PE=$pe"
        if [[ "$suite" == two_nodes && "$p" == 4 ]]; then
            mapping="ppr:2:node:PE=$pe"
            cmd+=(--report-bindings -x OMP_NUM_THREADS -x MIN_PHYSICAL_CORES)
        fi
        cmd+=(--map-by "$mapping" --bind-to core)
    fi
    if ((t>1)) && [[ -n "${LSB_JOBID:-}" && "${POLUS_BIND:-1}" == 1 ]]; then
        cmd+=(-n "$p" bash ./rank_bind.sh "$t")
    else
        cmd+=(-n "$p")
    fi
    local min_cores=0
    if [[ "$suite" == two_nodes && "$p" == 4 ]]; then min_cores=8; fi
    MIN_PHYSICAL_CORES="$min_cores" OMP_NUM_THREADS="$t" "${cmd[@]}" "$@"
}

export OMP_DYNAMIC=FALSE
export OMP_PROC_BIND=${OMP_PROC_BIND:-false}

cp solver_seq.c solver_hybrid.c Makefile run.sh rank_bind.sh results.py job_*.lsf "$out/"
{
    date
    hostname
    uname -a
    if command -v lscpu >/dev/null; then lscpu; fi
    "${CC:-cc}" --version
    "${MPICC:-mpicc}" -show 2>/dev/null || true
    env | sort | grep -E '^(LSB_(JOBID|QUEUE|MCPU_HOSTS|EFFECTIVE_RSRCREQ)|OMP_|MPIEXEC|POLUS_BIND)' || true
    echo "suite=$suite repeats=$repeats delta=$delta"
} > "$out/environment.txt"
printf 'mode,M,N,processes,threads,iterations,seconds,setup_seconds,delta,epsilon,step_norm,relative_residual,functional,status,px,py\n' > "$out/raw.csv"
printf 'reference,candidate,points,max_abs,l2,relative_l2\n' > "$out/checks.csv"

run_case() {
    local mode=$1 m=$2 n=$3 p=$4 t=$5 pe=$6 save=$7 line rep
    local name="$out/${mode}_${m}_${n}_p${p}_t${t}.csv"
    local cmd=(./seq)
    if [[ "$mode" == hybrid ]]; then
        cmd=(mpi_run "$p" "$t" "$pe" ./hybrid)
    elif [[ -n "${LSB_JOBID:-}" ]]; then
        cmd=(mpi_run 1 1 1 ./seq)
    fi
    for ((rep=1; rep<=repeats; rep++)); do
        line=$("${cmd[@]}" "$m" "$n" "$delta" 1000000)
        if [[ "$mode" == seq ]]; then
            IFS=, read -r mode_col m_col n_col threads rest <<< "$line"
            line="$mode_col,$m_col,$n_col,1,$threads,$rest,1,1"
        fi
        printf '%s\n' "$line" >> "$out/raw.csv"
    done
    if [[ "$save" == yes ]]; then
        "${cmd[@]}" "$m" "$n" "$delta" 1000000 "$name" > /dev/null
        if [[ "$mode" == hybrid ]]; then
            "$py" results.py compare "$out/seq_${m}_${n}_p1_t1.csv" "$name" >> "$out/checks.csv"
        fi
    fi
}

case "$suite" in
    small)
        run_case seq 80 80 1 1 1 yes
        run_case hybrid 80 80 1 4 4 yes
        run_case hybrid 80 80 2 4 4 yes
        ;;
    table)
        run_case seq 400 600 1 1 1 yes
        for t in 1 2 4 8; do
            save=no
            if ((t==8)); then save=yes; fi
            run_case hybrid 400 600 2 "$t" "$t" "$save"
        done
        run_case seq 800 1200 1 1 1 yes
        for t in 1 2 4 8; do
            pe=$t
            if ((t==8)); then pe=4; fi
            save=no
            if ((t==8)); then save=yes; fi
            run_case hybrid 800 1200 4 "$t" "$pe" "$save"
        done
        ;;
    two_nodes)
        if [[ -z "${LSB_JOBID:-}" || "${POLUS_BIND:-1}" != 1 ]]; then
            echo "Submit job_two_nodes.lsf with LSF binding enabled" >&2
            exit 1
        fi
        run_case seq 800 1200 1 1 1 yes
        run_case hybrid 800 1200 4 8 8 yes
        if ! awk -F, 'NR>1 { ++hosts[$10]; ++ranks }
            END {
                for (host in hosts) {
                    if (hosts[host]!=2) exit 1
                    ++nodes
                }
                exit !(ranks==4 && nodes==2)
            }' "$out/hybrid_800_1200_p4_t8.csv.domains.csv"; then
            echo "Expected two MPI ranks on each of two nodes" >&2
            exit 1
        fi
        ;;
    *) echo "Use small, table or two_nodes" >&2; exit 1 ;;
esac
"$py" results.py summary "$out/raw.csv" > "$out/summary.csv"
printf 'complete\n' > "$out/COMPLETED"
printf 'Saved: %s\n' "$out"
