"""Estimate FLOPs and bytes moved for an operator call from its input shapes.

The trace records input shapes and dtypes but not outputs or FLOP counts, so
both are derived here, per operator, with the usual analytic formulas:

* matmul family (mm, addmm, bmm, baddbmm, matmul, linear): 2*M*N*K per
  output batch; bytes = inputs + output.
* convolution: 2 * N * K * H_out * W_out * (C / groups) * R * S, with the
  output size from stride / padding / dilation in "Concrete Inputs".

Bytes count each input and the output once, i.e. the minimum traffic if
every tensor is read or written exactly once; real kernels can move more.
Estimators return None for shapes they cannot interpret.
"""
from __future__ import annotations

import ast
import math
from dataclasses import dataclass
from typing import Callable

from .trace import Op

DTYPE_BYTES = {
    "float": 4, "double": 8, "c10::Half": 2, "c10::BFloat16": 2, "long int": 8, "int": 4,
    "short int": 2, "signed char": 1, "unsigned char": 1, "bool": 1,
}


@dataclass
class Cost:
    flops: float
    bytes: float

    @property
    def intensity(self) -> float:
        """Arithmetic intensity, FLOP per byte."""
        return self.flops / self.bytes if self.bytes else math.inf


def _numel(dims: list[int]) -> int:
    return math.prod(dims) if dims else 1


def _elem_bytes(op: Op, i: int = 0) -> int:
    types = op.input_types
    return DTYPE_BYTES.get(types[i], 4) if i < len(types) else 4


def _tensor_bytes(op: Op, i: int) -> int:
    dims = op.input_dims
    if i >= len(dims) or not dims[i]:
        return 0
    return _numel(dims[i]) * _elem_bytes(op, i)


def _concrete(op: Op, i: int):
    """Parse a scalar or list from "Concrete Inputs", or None."""
    vals = op.args.get("Concrete Inputs", [])
    if i >= len(vals) or vals[i] in ("", None):
        return None
    try:
        return ast.literal_eval(vals[i])
    except (ValueError, SyntaxError):
        return None


def _batched_matmul(op: Op, a: list[int], b: list[int], extra_in: int = 0) -> Cost | None:
    """Cost of a [..., M, K] x [..., K, N] product with broadcast batch dims."""
    if len(a) < 1 or len(b) < 1:
        return None
    a2 = a if len(a) >= 2 else [1] + a
    b2 = b if len(b) >= 2 else b + [1]
    m, k, k2, n = a2[-2], a2[-1], b2[-2], b2[-1]
    if k != k2:
        return None
    batch_a, batch_b = a2[:-2], b2[:-2]
    width = max(len(batch_a), len(batch_b))
    batch_a = [1] * (width - len(batch_a)) + batch_a
    batch_b = [1] * (width - len(batch_b)) + batch_b
    batch = math.prod(max(x, y) for x, y in zip(batch_a, batch_b)) if width else 1
    size = _elem_bytes(op)
    out = batch * m * n * size
    return Cost(2.0 * batch * m * n * k, _numel(a) * size + _numel(b) * size + out + extra_in)


def _mm(op: Op) -> Cost | None:  # mm(a, b), bmm(a, b), matmul(a, b)
    d = op.input_dims
    return _batched_matmul(op, d[0], d[1]) if len(d) >= 2 else None


def _addmm(op: Op) -> Cost | None:  # addmm(bias, a, b), baddbmm(bias, a, b)
    d = op.input_dims
    return _batched_matmul(op, d[1], d[2], extra_in=_tensor_bytes(op, 0)) if len(d) >= 3 else None


def _linear(op: Op) -> Cost | None:  # linear(x, W[out, in], bias)
    d = op.input_dims
    if len(d) < 2 or len(d[1]) != 2:
        return None
    x, (out_f, in_f) = d[0], d[1]
    if not x or x[-1] != in_f:
        return None
    rows = _numel(x[:-1])
    size = _elem_bytes(op)
    nbytes = (_numel(x) + out_f * in_f + rows * out_f) * size + _tensor_bytes(op, 2)
    return Cost(2.0 * rows * in_f * out_f, nbytes)


def _conv2d(op: Op, stride_at: int = 3, padding_at: int = 4) -> Cost | None:
    # conv2d / convolution / _convolution(input, weight, bias, stride, padding, dilation, ...)
    d = op.input_dims
    if len(d) < 2 or len(d[0]) != 4 or len(d[1]) != 4:
        return None
    (n, c, h, w), (k, cg, r, s) = d[0], d[1]
    stride, padding, dilation = (_concrete(op, i) for i in (stride_at, padding_at, 5))
    stride, padding, dilation = stride or [1, 1], padding or [0, 0], dilation or [1, 1]
    if isinstance(padding, str):  # padding="same" / "valid" are not handled
        return None
    if len(stride) == 1: stride = stride * 2
    if len(padding) == 1: padding = padding * 2
    if len(dilation) == 1: dilation = dilation * 2
    ho = (h + 2 * padding[0] - dilation[0] * (r - 1) - 1) // stride[0] + 1
    wo = (w + 2 * padding[1] - dilation[1] * (s - 1) - 1) // stride[1] + 1
    if ho <= 0 or wo <= 0:
        return None
    size = _elem_bytes(op)
    out = n * k * ho * wo
    flops = 2.0 * out * cg * r * s
    nbytes = (n * c * h * w + k * cg * r * s + out) * size + _tensor_bytes(op, 2)
    return Cost(flops, nbytes)


def _mkldnn_conv(op: Op) -> Cost | None:
    # mkldnn_convolution(input, weight, bias, padding, stride, dilation, groups):
    # padding comes before stride, unlike aten::conv2d.
    return _conv2d(op, stride_at=4, padding_at=3)


def _broadcast(shapes: list[list[int]]) -> list[int] | None:
    """NumPy-style broadcast of input shapes; None if they are incompatible."""
    width = max(len(s) for s in shapes)
    out = []
    for dims in zip(*([1] * (width - len(s)) + list(s) for s in shapes)):
        sizes = {x for x in dims if x != 1}
        if len(sizes) > 1:
            return None
        out.append(sizes.pop() if sizes else 1)
    return out


def _elementwise(flops_per_elem: float, reads: int):
    """Ops that touch every element of input 0 and write a same-sized output.

    `reads` is how many tensor operands are read (2 for add(a, b)). Each is
    read at its own size; the output takes the broadcast shape of all of them,
    so the estimate does not depend on operand order.
    """
    def est(op: Op) -> Cost | None:
        d = op.input_dims
        if not d or not d[0]:
            return None
        shapes = [d[i] for i in range(min(reads, len(d))) if d[i]]
        out = _broadcast(shapes)
        if out is None:
            return None
        n = _numel(out)
        size = _elem_bytes(op)
        read = sum(_tensor_bytes(op, i) for i in range(min(reads, len(d))))
        return Cost(flops_per_elem * n, read + n * size)
    return est


def _reduce(op: Op) -> Cost | None:
    """Reductions and pools: read the input once, write a much smaller output."""
    d = op.input_dims
    if not d or not d[0]:
        return None
    n = _numel(d[0])
    return Cost(float(n), n * _elem_bytes(op))


def _max_pool2d(op: Op) -> Cost | None:
    # max_pool2d(input, kernel, stride, padding, dilation, ceil_mode)
    d = op.input_dims
    if not d or len(d[0]) != 4:
        return None
    n, c, h, w = d[0]
    kernel = _concrete(op, 1) or [1, 1]
    stride = _concrete(op, 2) or kernel
    padding = _concrete(op, 3) or [0, 0]
    if len(kernel) == 1: kernel = kernel * 2
    if len(stride) == 1: stride = stride * 2
    if len(padding) == 1: padding = padding * 2
    ho = (h + 2 * padding[0] - kernel[0]) // stride[0] + 1
    wo = (w + 2 * padding[1] - kernel[1]) // stride[1] + 1
    if ho <= 0 or wo <= 0:
        return None
    size = _elem_bytes(op)
    out = n * c * ho * wo
    return Cost(float(out * kernel[0] * kernel[1]), (n * c * h * w + out) * size)


ESTIMATORS: dict[str, Callable[[Op], Cost | None]] = {
    "aten::mm": _mm,
    "aten::bmm": _mm,
    "aten::matmul": _mm,
    "aten::addmm": _addmm,
    "aten::baddbmm": _addmm,
    "aten::linear": _linear,
    "aten::conv2d": _conv2d,
    "aten::convolution": _conv2d,
    "aten::_convolution": _conv2d,
    "aten::mkldnn_convolution": _mkldnn_conv,
    # Elementwise. FLOPs per element are nominal (1 for an add or compare);
    # transcendental ops cost more instructions, which the trace can't tell us.
    "aten::relu": _elementwise(1, 1),
    "aten::relu_": _elementwise(1, 1),
    "aten::clamp_min_": _elementwise(1, 1),
    "aten::gelu": _elementwise(8, 1),
    "aten::tanh": _elementwise(8, 1),
    "aten::sigmoid": _elementwise(4, 1),
    "aten::add": _elementwise(1, 2),
    "aten::add_": _elementwise(1, 2),
    "aten::sub": _elementwise(1, 2),
    "aten::mul": _elementwise(1, 2),
    "aten::mul_": _elementwise(1, 2),
    "aten::div": _elementwise(1, 2),
    "aten::div_": _elementwise(1, 2),
    "aten::dropout": _elementwise(1, 1),
    # Normalisation: read input (+ small params), write output, ~a few FLOPs each.
    "aten::batch_norm": _elementwise(2, 1),
    "aten::native_batch_norm": _elementwise(2, 1),
    "aten::layer_norm": _elementwise(5, 1),
    "aten::native_layer_norm": _elementwise(5, 1),
    "aten::softmax": _elementwise(4, 1),
    "aten::_softmax": _elementwise(4, 1),
    "aten::max_pool2d": _max_pool2d,
    "aten::max_pool2d_with_indices": _max_pool2d,
    "aten::mean": _reduce,
    "aten::sum": _reduce,
    "aten::adaptive_avg_pool2d": _reduce,
}


def estimate(op: Op) -> Cost | None:
    """FLOPs and bytes for one call, or None if the op or its shapes are unknown."""
    fn = ESTIMATORS.get(op.name)
    return fn(op) if fn else None
