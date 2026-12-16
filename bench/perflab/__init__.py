"""Python bindings for the PerfLab C kernels.

Loads bin/libperflab.so (build it with `make lib`) and exposes the matmul and
softmax kernels as functions on NumPy float32 arrays.
"""
from ._lib import (
    KernelUnavailable,
    available,
    matmul,
    matmul_kernels,
    set_threads,
    softmax,
    softmax_kernels,
    threads,
)

__all__ = [
    "KernelUnavailable",
    "available",
    "matmul",
    "matmul_kernels",
    "set_threads",
    "softmax",
    "softmax_kernels",
    "threads",
]
