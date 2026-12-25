"""The Python bindings give the same results as NumPy in float64."""
import numpy as np
import pytest

import perflab

RNG = np.random.default_rng(0)


def runnable(kind: str, names: list[str]) -> list[str]:
    return [n for n in names if perflab.available(kind, n)]


MATMUL = runnable("matmul", perflab.matmul_kernels())
SOFTMAX = runnable("softmax", perflab.softmax_kernels())


@pytest.mark.parametrize("kernel", MATMUL)
@pytest.mark.parametrize("n", [1, 7, 64, 129])
def test_matmul_matches_numpy(kernel, n):
    a = RNG.uniform(-1, 1, (n, n)).astype(np.float32)
    b = RNG.uniform(-1, 1, (n, n)).astype(np.float32)
    ref = a.astype(np.float64) @ b.astype(np.float64)
    # Same scaled tolerance as tests/test_matmul.c.
    np.testing.assert_allclose(perflab.matmul(a, b, kernel), ref, rtol=0, atol=1e-6 * n + 1e-6)


@pytest.mark.parametrize("kernel", SOFTMAX)
@pytest.mark.parametrize("shape", [(1, 1), (3, 7), (8, 1000)])
def test_softmax_matches_numpy(kernel, shape):
    x = RNG.uniform(-10, 10, shape).astype(np.float32)
    x64 = x.astype(np.float64)
    e = np.exp(x64 - x64.max(axis=1, keepdims=True))
    ref = e / e.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(perflab.softmax(x, kernel), ref, rtol=1e-5, atol=1e-30)


def test_inputs_are_converted():
    # float64 and non-contiguous (transposed) inputs must be copied, not misread.
    a = RNG.uniform(-1, 1, (16, 16))
    b = RNG.uniform(-1, 1, (16, 16)).T
    np.testing.assert_allclose(perflab.matmul(a, b, "ikj"), a @ b, atol=1e-4)


def test_bad_shapes_and_names():
    with pytest.raises(ValueError):
        perflab.matmul(np.ones((2, 3), np.float32), np.ones((3, 2), np.float32))
    with pytest.raises(ValueError):
        perflab.softmax(np.ones(5, np.float32))
    with pytest.raises(KeyError):
        perflab.matmul(np.ones((2, 2), np.float32), np.ones((2, 2), np.float32), "no_such_kernel")
    with pytest.raises(KeyError):
        perflab.available("softmax", "no_such_kernel")


def test_thread_setting_round_trips():
    before = perflab.threads()
    perflab.set_threads(2)
    try:
        assert perflab.threads() == 2
    finally:
        perflab.set_threads(0)
    assert perflab.threads() == before


@pytest.mark.skipif("avx2_packed_mt" not in MATMUL, reason="needs AVX2")
@pytest.mark.parametrize("t", [1, 3])
def test_threaded_kernel_with_explicit_threads(t):
    a = RNG.uniform(-1, 1, (96, 96)).astype(np.float32)
    perflab.set_threads(t)
    try:
        np.testing.assert_allclose(perflab.matmul(a, a, "avx2_packed_mt"), a @ a, atol=1e-4)
    finally:
        perflab.set_threads(0)


def test_out_parameter():
    a = RNG.uniform(-1, 1, (32, 32)).astype(np.float32)
    out = np.empty((32, 32), np.float32)
    assert perflab.matmul(a, a, "ikj", out=out) is out
    np.testing.assert_allclose(out, a @ a, atol=1e-4)
    with pytest.raises(ValueError):
        perflab.matmul(a, a, "ikj", out=a)  # aliases an input
    with pytest.raises(ValueError):
        perflab.matmul(a, a, "ikj", out=np.empty((32, 32), np.float64))

    x = RNG.uniform(-5, 5, (4, 50)).astype(np.float32)
    expected = perflab.softmax(x, "3pass")
    assert perflab.softmax(x, "3pass", out=x) is x  # in place is allowed
    np.testing.assert_array_equal(x, expected)
    with pytest.raises(ValueError):
        perflab.softmax(x, "3pass", out=np.empty((4, 50), np.float32).T)


@pytest.mark.parametrize("kernel", SOFTMAX)
def test_softmax_in_place(kernel):
    # kernels/softmax.h promises x and y may be the same buffer.
    x = RNG.uniform(-10, 10, (5, 1037)).astype(np.float32)
    expected = perflab.softmax(x, kernel)
    perflab.softmax(x, kernel, out=x)
    np.testing.assert_array_equal(x, expected)
