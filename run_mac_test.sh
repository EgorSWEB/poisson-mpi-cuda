#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
cc=${CC:-gcc-15}
wrapper=${MPICC:-mpicc}
export OMPI_CC="$cc"
export MPICH_CC="$cc"
make -B CC="$cc" MPICC="$wrapper"
bash run.sh small
