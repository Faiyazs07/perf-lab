"""ctypes bindings over kernels/api.h."""
from __future__ import annotations

import ctypes
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
_FLOATS = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")


class KernelUnavailable(RuntimeError):
    """The kernel exists but needs CPU instructions this machine lacks."""


@lru_cache(maxsize=1)
def _lib() -> ctypes.CDLL:
    path = Path(os.environ.get("PERFLAB_LIB", _REPO / "bin" / "libperflab.so"))
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run 'make lib' in {_REPO}")
    lib = ctypes.CDLL(str(path))
    for kind in ("matmul", "softmax"):
        getattr(lib, f"pl_{kind}_count").restype = ctypes.c_int
        getattr(lib, f"pl_{kind}_name").restype = ctypes.c_char_p
        getattr(lib, f"pl_{kind}_name").argtypes = [ctypes.c_int]
        getattr(lib, f"pl_{kind}_available").argtypes = [ctypes.c_char_p]
    lib.pl_matmul_run.argtypes = [ctypes.c_char_p, ctypes.c_int, _FLOATS, _FLOATS, _FLOATS]
    lib.pl_softmax_run.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, _FLOATS, _FLOATS]
    lib.pl_set_threads.argtypes = [ctypes.c_int]
    lib.pl_threads.restype = ctypes.c_int
    return lib


def _names(kind: str) -> list[str]:
    lib = _lib()
    count = getattr(lib, f"pl_{kind}_count")()
    return [getattr(lib, f"pl_{kind}_name")(i).decode() for i in range(count)]


def matmul_kernels() -> list[str]:
    """All registered matmul kernels, including ones this CPU cannot run."""
    return _names("matmul")


def softmax_kernels() -> list[str]:
    """All registered softmax kernels, including ones this CPU cannot run."""
    return _names("softmax")


def available(kind: str, name: str) -> bool:
    """Whether kernel `name` of `kind` ('matmul' or 'softmax') runs on this CPU."""
    r = getattr(_lib(), f"pl_{kind}_available")(name.encode())
    if r < 0:
        raise KeyError(f"unknown {kind} kernel {name!r}")
    return bool(r)


def _check(code: int, kind: str, name: str) -> None:
    if code == -1:
        raise KeyError(f"unknown {kind} kernel {name!r}")
    if code == -2:
        raise KernelUnavailable(f"{kind} kernel {name!r} is not supported on this CPU")


def _output(out: np.ndarray | None, shape: tuple[int, ...]) -> np.ndarray:
    """A fresh output array, or `out` after checking it can be written in place.

    Reusing an output avoids a new allocation per call; for large arrays the
    first-touch page faults of a fresh one cost about 30% of softmax time."""
    if out is None:
        return np.empty(shape, dtype=np.float32)
    if out.shape != shape or out.dtype != np.float32 or not out.flags.c_contiguous \
            or not out.flags.writeable:
        raise ValueError(f"out must be a writeable C-contiguous float32 array of shape {shape}")
    return out


def matmul(a: np.ndarray, b: np.ndarray, kernel: str = "avx2_packed",
           out: np.ndarray | None = None) -> np.ndarray:
    """C = A @ B for square float32 matrices, using the named C kernel.

    If `out` is given the result is written there (it must not share memory
    with `a` or `b`) and returned."""
    a = np.ascontiguousarray(a, dtype=np.float32)
    b = np.ascontiguousarray(b, dtype=np.float32)
    n = a.shape[0]
    if a.shape != (n, n) or b.shape != (n, n):
        raise ValueError(f"expected two square matrices of the same size, got {a.shape} and {b.shape}")
    c = _output(out, (n, n))
    if out is not None and (np.shares_memory(c, a) or np.shares_memory(c, b)):
        raise ValueError("out must not share memory with the inputs")
    _check(_lib().pl_matmul_run(kernel.encode(), n, a, b, c), "matmul", kernel)
    return c


def softmax(x: np.ndarray, kernel: str = "avx2_3pass",
            out: np.ndarray | None = None) -> np.ndarray:
    """Row-wise softmax of a 2-D float32 array, using the named C kernel.

    If `out` is given the result is written there and returned; `out` may be
    `x` itself for an in-place softmax."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    if x.ndim != 2:
        raise ValueError(f"expected a 2-D array, got shape {x.shape}")
    y = _output(out, x.shape)
    _check(_lib().pl_softmax_run(kernel.encode(), x.shape[0], x.shape[1], x, y), "softmax", kernel)
    return y


def set_threads(t: int) -> None:
    """Thread count for the *_mt kernels (0 = PL_THREADS or all CPUs)."""
    _lib().pl_set_threads(t)


def threads() -> int:
    return _lib().pl_threads()
