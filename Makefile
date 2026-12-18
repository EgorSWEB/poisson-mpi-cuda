CC = cc
MPICC = mpicc
CFLAGS = -O2 -std=c99 -Wall -Wextra

all: seq mpi

seq: solver_seq.c
	$(CC) $(CFLAGS) solver_seq.c -o seq -lm

mpi: solver_mpi.c
	$(MPICC) $(CFLAGS) solver_mpi.c -o mpi -lm
