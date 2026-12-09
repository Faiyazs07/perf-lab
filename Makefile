CC ?= gcc
CFLAGS ?= -O2 -march=native -Wall -Wextra
N ?= 512

KERNEL_SRC = kernels/matmul.c kernels/matmul_avx2.c kernels/threads.c
KERNEL_HDR = kernels/matmul.h kernels/alloc.h kernels/tiles.h

bin/bench_matmul: kernels/bench_matmul.c $(KERNEL_SRC) $(KERNEL_HDR)
	mkdir -p bin
	$(CC) $(CFLAGS) -DPL_CFLAGS='"$(CFLAGS)"' -o $@ kernels/bench_matmul.c $(KERNEL_SRC) -lm -lpthread

bin/test_matmul: tests/test_matmul.c $(KERNEL_SRC) $(KERNEL_HDR)
	mkdir -p bin
	$(CC) $(CFLAGS) -Ikernels -o $@ tests/test_matmul.c $(KERNEL_SRC) -lm -lpthread

# Same tests with tiny tiles, so every blocking loop (including NC, which is
# 1024 by default) has several blocks and a remainder at small test sizes.
SMALL_TILES = -DBLOCK_I=8 -DBLOCK_K=12 -DBLOCK_J=24 -DMC=18 -DKC=20 -DNC=40
bin/test_matmul_small_tiles: tests/test_matmul.c $(KERNEL_SRC) $(KERNEL_HDR)
	mkdir -p bin
	$(CC) $(CFLAGS) $(SMALL_TILES) -Ikernels -o $@ tests/test_matmul.c $(KERNEL_SRC) -lm -lpthread

bench: bin/bench_matmul
	./bin/bench_matmul -n $(N)

test: bin/test_matmul bin/test_matmul_small_tiles
	./bin/test_matmul
	./bin/test_matmul_small_tiles

# AddressSanitizer + UBSan build of the tests: catches out-of-bounds edge handling.
bin/test_matmul_asan: tests/test_matmul.c $(KERNEL_SRC) $(KERNEL_HDR)
	mkdir -p bin
	$(CC) -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -march=native -Wall -Wextra $(SMALL_TILES) \
		-Ikernels -o $@ tests/test_matmul.c $(KERNEL_SRC) -lm -lpthread

asan: bin/test_matmul_asan
	./bin/test_matmul_asan

# ThreadSanitizer build: checks the *_mt kernels for data races.
bin/test_matmul_tsan: tests/test_matmul.c $(KERNEL_SRC) $(KERNEL_HDR)
	mkdir -p bin
	$(CC) -O1 -g -fsanitize=thread -march=native -Wall -Wextra $(SMALL_TILES) \
		-Ikernels -o $@ tests/test_matmul.c $(KERNEL_SRC) -lm -lpthread

tsan: bin/test_matmul_tsan
	PL_THREADS=3 ./bin/test_matmul_tsan

clean:
	rm -rf bin

.PHONY: bench test asan tsan clean
