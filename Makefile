CC = cc
HOST_COMP = mpicc
NVCC = nvcc
ARCH = sm_60
PTXAS_FLAGS =
CFLAGS = -O2 -std=c99 -Wall -Wextra

all: cpu gpu

cpu: seq omp mpi hybrid

seq: solver_cpu.c geometry.h profile.h
	$(CC) $(CFLAGS) solver_cpu.c -o seq -lm

omp: solver_cpu.c geometry.h profile.h
	$(CC) $(CFLAGS) -fopenmp solver_cpu.c -o omp -lm

mpi: solver_mpi.c grid.h geometry.h profile.h
	$(HOST_COMP) $(CFLAGS) solver_mpi.c -o mpi -lm

hybrid: solver_mpi.c grid.h geometry.h profile.h
	$(HOST_COMP) $(CFLAGS) -fopenmp solver_mpi.c -o hybrid -lm

gpu: solver_cuda.cu grid.h geometry.h profile.h
	$(NVCC) -O3 -std=c++11 -arch=$(ARCH) -ccbin=$(HOST_COMP) --fmad=false $(PTXAS_FLAGS) -c solver_cuda.cu -o solver_cuda.o
	$(NVCC) -arch=$(ARCH) -ccbin=$(HOST_COMP) solver_cuda.o -o gpu

clean:
	rm -f seq omp mpi hybrid gpu solver_cuda.o

.PHONY: all cpu clean
