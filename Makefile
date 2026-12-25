CC ?= gcc
CFLAGS ?= -O2 -march=native -Wall -Wextra
N ?= 512

KERNEL_SRC = kernels/matmul.c kernels/matmul_avx2.c kernels/threads.c
LIBS = -lm -lpthread
DEFS =

# OpenBLAS baseline: on by default when cblas.h is found; BLAS=0 turns it off.
BLAS ?= $(shell echo '\#include <cblas.h>' | $(CC) -E - >/dev/null 2>&1 && echo 1 || echo 0)
ifeq ($(BLAS),1)
KERNEL_SRC += kernels/matmul_blas.c
DEFS += -DPL_HAVE_BLAS
LIBS += -lopenblas
endif
# Commit the binaries are built from, printed in every benchmark header.
# "-dirty" marks uncommitted changes: such numbers cannot be reproduced.
GIT_REV := $(shell git rev-parse --short=12 HEAD 2>/dev/null || echo unknown)$(shell git diff --quiet HEAD -- 2>/dev/null || echo -dirty)

KERNEL_HDR = kernels/matmul.h kernels/alloc.h kernels/tiles.h kernels/threads.h

bin/bench_matmul: kernels/bench_matmul.c kernels/bench_common.h $(KERNEL_SRC) $(KERNEL_HDR)
	mkdir -p bin
	$(CC) $(CFLAGS) $(DEFS) -DPL_CFLAGS='"$(CFLAGS)"' -DPL_COMMIT='"$(GIT_REV)"' -o $@ kernels/bench_matmul.c $(KERNEL_SRC) $(LIBS)

bin/test_matmul: tests/test_matmul.c $(KERNEL_SRC) $(KERNEL_HDR)
	mkdir -p bin
	$(CC) $(CFLAGS) $(DEFS) -Ikernels -o $@ tests/test_matmul.c $(KERNEL_SRC) $(LIBS)

# Same tests with tiny tiles, so every blocking loop (including NC, which is
# 1024 by default) has several blocks and a remainder at small test sizes.
SMALL_TILES = -DBLOCK_I=8 -DBLOCK_K=12 -DBLOCK_J=24 -DMC=18 -DKC=20 -DNC=40
bin/test_matmul_small_tiles: tests/test_matmul.c $(KERNEL_SRC) $(KERNEL_HDR)
	mkdir -p bin
	$(CC) $(CFLAGS) $(DEFS) $(SMALL_TILES) -Ikernels -o $@ tests/test_matmul.c $(KERNEL_SRC) $(LIBS)

SOFTMAX_SRC = kernels/softmax.c kernels/softmax_avx2.c kernels/softmax_mt.c kernels/threads.c
SOFTMAX_HDR = kernels/softmax.h kernels/alloc.h kernels/threads.h kernels/simd_exp.h

bin/test_softmax: tests/test_softmax.c $(SOFTMAX_SRC) $(SOFTMAX_HDR)
	mkdir -p bin
	$(CC) $(CFLAGS) -Ikernels -o $@ tests/test_softmax.c $(SOFTMAX_SRC) -lm -lpthread

bin/test_exp: tests/test_exp.c kernels/simd_exp.h
	mkdir -p bin
	$(CC) $(CFLAGS) -Ikernels -o $@ tests/test_exp.c -lm

bin/bench_softmax: kernels/bench_softmax.c kernels/bench_common.h $(SOFTMAX_SRC) $(SOFTMAX_HDR)
	mkdir -p bin
	$(CC) $(CFLAGS) -DPL_CFLAGS='"$(CFLAGS)"' -DPL_COMMIT='"$(GIT_REV)"' -Ikernels -o $@ \
		kernels/bench_softmax.c $(SOFTMAX_SRC) -lm -lpthread

bench-softmax: bin/bench_softmax
	./bin/bench_softmax

# Shared library with every kernel and the by-name API, for the Python
# bindings in bench/. -fPIC is needed for a shared object; the kernels
# are otherwise built exactly as for the benchmarks.
LIB_SRC = $(sort $(KERNEL_SRC) $(SOFTMAX_SRC)) kernels/api.c
bin/libperflab.so: $(LIB_SRC) $(KERNEL_HDR) $(SOFTMAX_HDR) kernels/api.h
	mkdir -p bin
	$(CC) $(CFLAGS) $(DEFS) -fPIC -shared -Ikernels -o $@ $(LIB_SRC) $(LIBS)

lib: bin/libperflab.so

bin/peak: kernels/peak.c
	mkdir -p bin
	$(CC) $(CFLAGS) -o $@ kernels/peak.c -lpthread

# Compute ceiling for the roofline: peak FMA throughput, 1 core and all cores.
peak: bin/peak
	./bin/peak

bin/stream: kernels/stream.c kernels/alloc.h
	mkdir -p bin
	$(CC) $(CFLAGS) -o $@ kernels/stream.c -lpthread

# Memory ceiling for the roofline: STREAM-style triad bandwidth.
stream: bin/stream
	./bin/stream

# Measures ceilings and kernels, then draws 1-thread and all-thread rooflines
# into results/. RN is the matrix size used for the kernel points.
RN ?= 1024
comma := ,
ST_KERNELS = naive,ikj,blocked,avx2_blocked,avx2_packed$(if $(filter 1,$(BLAS)),$(comma)openblas)
MT_KERNELS = avx2_packed_mt$(if $(filter 1,$(BLAS)),$(comma)openblas_mt)
roofline: bin/peak bin/stream bin/bench_matmul
	mkdir -p results
	./bin/peak > results/peak.csv
	./bin/stream > results/stream.csv
	./bin/bench_matmul -n $(RN) -r 5 -t 1 -k $(ST_KERNELS) > results/bench_1t.csv
	./bin/bench_matmul -n $(RN) -r 5 -k $(MT_KERNELS) > results/bench_mt.csv
	python3 scripts/roofline.py --peak results/peak.csv --stream results/stream.csv \
		--bench results/bench_1t.csv --threads 1 -o results/roofline_1t.svg
	python3 scripts/roofline.py --peak results/peak.csv --stream results/stream.csv \
		--bench results/bench_mt.csv --threads all -o results/roofline_mt.svg

bench: bin/bench_matmul
	./bin/bench_matmul -n $(N)

test: bin/test_matmul bin/test_matmul_small_tiles bin/test_exp bin/test_softmax
	./bin/test_matmul
	./bin/test_matmul_small_tiles
	./bin/test_exp
	./bin/test_softmax

# AddressSanitizer + UBSan build of the tests: catches out-of-bounds edge handling.
bin/test_matmul_asan: tests/test_matmul.c $(KERNEL_SRC) $(KERNEL_HDR)
	mkdir -p bin
	$(CC) -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -march=native -Wall -Wextra $(DEFS) $(SMALL_TILES) \
		-Ikernels -o $@ tests/test_matmul.c $(KERNEL_SRC) $(LIBS)

bin/test_softmax_asan: tests/test_softmax.c $(SOFTMAX_SRC) $(SOFTMAX_HDR)
	mkdir -p bin
	$(CC) -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -march=native -Wall -Wextra \
		-Ikernels -o $@ tests/test_softmax.c $(SOFTMAX_SRC) -lm -lpthread

asan: bin/test_matmul_asan bin/test_softmax_asan
	./bin/test_matmul_asan
	./bin/test_softmax_asan

# ThreadSanitizer build: checks the *_mt kernels for data races.
bin/test_matmul_tsan: tests/test_matmul.c $(KERNEL_SRC) $(KERNEL_HDR)
	mkdir -p bin
	$(CC) -O1 -g -fsanitize=thread -march=native -Wall -Wextra $(DEFS) $(SMALL_TILES) \
		-Ikernels -o $@ tests/test_matmul.c $(KERNEL_SRC) $(LIBS)

bin/test_softmax_tsan: tests/test_softmax.c $(SOFTMAX_SRC) $(SOFTMAX_HDR)
	mkdir -p bin
	$(CC) -O1 -g -fsanitize=thread -march=native -Wall -Wextra \
		-Ikernels -o $@ tests/test_softmax.c $(SOFTMAX_SRC) -lm -lpthread

tsan: bin/test_matmul_tsan bin/test_softmax_tsan
	PL_THREADS=3 ./bin/test_matmul_tsan
	PL_THREADS=3 ./bin/test_softmax_tsan

clean:
	rm -rf bin

.PHONY: lib bench bench-softmax peak stream roofline test asan tsan clean
