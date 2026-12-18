#!/bin/bash
set -euo pipefail
threads=$1
shift
read -r _ allowed < <(grep '^Cpus_allowed_list:' "/proc/$$/status")
declare -A lanes
cpus=()
IFS=, read -r -a ranges <<< "$allowed"
for range in "${ranges[@]}"; do
    first=${range%-*}
    last=${range#*-}
    for ((cpu=first; cpu<=last; cpu++)); do
        path="/sys/devices/system/cpu/cpu$cpu/topology"
        read -r socket < "$path/physical_package_id"
        read -r core < "$path/core_id"
        key="$socket:$core"
        lane=${lanes[$key]:-0}
        cpus[$lane]="${cpus[$lane]:-} $cpu"
        lanes[$key]=$((lane+1))
    done
done
read -r -a ordered <<< "${cpus[*]}"
min_cores=${MIN_PHYSICAL_CORES:-0}
if ((min_cores>0)); then
    if ((${#lanes[@]} < min_cores)); then
        printf 'Rank on %s can see %s physical cores, requested %s\n' \
               "$(hostname)" "${#lanes[@]}" "$min_cores" >&2
        exit 1
    fi
    printf 'Rank %s on %s: %s physical cores, OpenMP CPUs %s\n' \
           "${OMPI_COMM_WORLD_RANK:-unknown}" "$(hostname)" "${#lanes[@]}" "${ordered[*]:0:threads}" >&2
fi
if ((${#ordered[@]} < threads)); then
    printf 'Rank can see %s hardware threads, requested %s\n' "${#ordered[@]}" "$threads" >&2
    exit 1
fi
export GOMP_CPU_AFFINITY="${ordered[*]:0:threads}"
export OMP_PROC_BIND=true
unset OMP_PLACES
exec "$@"
