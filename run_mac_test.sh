#!/bin/bash

echo "Test on MacBook"

make CC=gcc-15

echo "========================================="
echo "Seq (80*80)"
./seq 80 80 1e-10 1000000 solution_mac_seq_80.csv
echo "========================================="

echo "Omp - 4 threads (80*80)"
env -u OMP_PLACES OMP_DYNAMIC=FALSE OMP_PROC_BIND=FALSE OMP_NUM_THREADS=4 ./omp 80 80 1e-10 1000000 solution_mac_omp_80.csv


echo "========================================="
echo "Seq (800*800)"
./seq 800 800 1e-10 1000000 solution_mac_seq_800.csv
echo "========================================="

echo "Omp - 4 threads (800*800)"
env -u OMP_PLACES OMP_DYNAMIC=FALSE OMP_PROC_BIND=FALSE OMP_NUM_THREADS=4 ./omp 800 800 1e-10 1000000 solution_mac_omp_800.csv