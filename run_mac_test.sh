#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
make CC="${CC:-cc}" MPICC="${MPICC:-mpicc}"
bash run.sh small
