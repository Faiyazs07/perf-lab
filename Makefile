CC ?= gcc
CFLAGS ?= -O2 -march=native -Wall -Wextra
N ?= 512

KERNEL_SRC = kernels/matmul.c kernels/matmul_avx2.c
KERNEL_HDR = kernels/matmul.h kernels/alloc.h kernels/tiles.h

bin/bench_matmul: kernels/bench_matmul.c $(KERNEL_SRC) $(KERNEL_HDR)
	mkdir -p bin
	$(CC) $(CFLAGS) -DPL_CFLAGS='"$(CFLAGS)"' -o $@ kernels/bench_matmul.c $(KERNEL_SRC) -lm

bin/test_matmul: tests/test_matmul.c $(KERNEL_SRC) $(KERNEL_HDR)
	mkdir -p bin
	$(CC) $(CFLAGS) -Ikernels -o $@ tests/test_matmul.c $(KERNEL_SRC) -lm

bench: bin/bench_matmul
	./bin/bench_matmul -n $(N)

test: bin/test_matmul
	./bin/test_matmul

# AddressSanitizer + UBSan build of the tests: catches out-of-bounds edge handling.
bin/test_matmul_asan: tests/test_matmul.c $(KERNEL_SRC) $(KERNEL_HDR)
	mkdir -p bin
	$(CC) -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -march=native -Wall -Wextra \
		-Ikernels -o $@ tests/test_matmul.c $(KERNEL_SRC) -lm

asan: bin/test_matmul_asan
	./bin/test_matmul_asan

clean:
	rm -rf bin

.PHONY: bench test asan clean
