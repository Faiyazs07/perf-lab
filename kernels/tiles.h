/* Tile sizes shared by the blocked kernels. Override at compile time with
 * -DBLOCK_I=... -DBLOCK_K=... -DBLOCK_J=... (see scripts/tile_sweep.py).
 *
 * Defaults come from tile_sweep.py on the dev container (Xeon @ 2.1 GHz,
 * avx2_blocked, n=1024 and 2048). A 64 x 256 float tile of B is 64 KiB. */
#ifndef PL_TILES_H
#define PL_TILES_H

#ifndef BLOCK_I
#define BLOCK_I 64
#endif
#ifndef BLOCK_K
#define BLOCK_K 64
#endif
#ifndef BLOCK_J
#define BLOCK_J 256
#endif

static inline int min_int(int a, int b) { return a < b ? a : b; }
#endif
