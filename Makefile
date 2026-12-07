CC ?= gcc
CFLAGS ?= -O2 -march=native -Wall -Wextra
N ?= 512

bin/bench_matmul: kernels/bench_matmul.c kernels/matmul.c kernels/matmul.h
	mkdir -p bin
	$(CC) $(CFLAGS) -o $@ kernels/bench_matmul.c kernels/matmul.c -lm

bench: bin/bench_matmul
	./bin/bench_matmul $(N)

clean:
	rm -rf bin

.PHONY: bench clean
