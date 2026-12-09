CC ?= gcc
CFLAGS ?= -O2 -march=native -Wall -Wextra
N ?= 512

KERNEL_SRC = kernels/matmul.c
KERNEL_HDR = kernels/matmul.h

bin/bench_matmul: kernels/bench_matmul.c $(KERNEL_SRC) $(KERNEL_HDR)
	mkdir -p bin
	$(CC) $(CFLAGS) -o $@ kernels/bench_matmul.c $(KERNEL_SRC) -lm

bin/test_matmul: tests/test_matmul.c $(KERNEL_SRC) $(KERNEL_HDR)
	mkdir -p bin
	$(CC) $(CFLAGS) -Ikernels -o $@ tests/test_matmul.c $(KERNEL_SRC) -lm

bench: bin/bench_matmul
	./bin/bench_matmul $(N)

test: bin/test_matmul
	./bin/test_matmul

clean:
	rm -rf bin

.PHONY: bench test clean
