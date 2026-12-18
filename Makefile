CC = cc
MPICC = mpicc
CFLAGS = -O2 -std=c99 -Wall -Wextra

all: seq hybrid

seq: solver_seq.c
	$(CC) $(CFLAGS) solver_seq.c -o seq -lm

hybrid: solver_hybrid.c
	$(MPICC) $(CFLAGS) -fopenmp solver_hybrid.c -o hybrid -lm

clean:
	rm -f seq hybrid

.PHONY: all clean
