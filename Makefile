CC = gcc
CFLAGS = -O2 -std=c99 -Wall -Wextra
LDLIBS = -lm

all: seq omp

seq: solver.c
	$(CC) $(CFLAGS) solver.c -o seq $(LDLIBS)

omp: solver.c
	$(CC) $(CFLAGS) -fopenmp solver.c -o omp $(LDLIBS)
