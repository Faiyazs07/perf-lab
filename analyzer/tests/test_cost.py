"""Cost formulas checked against hand calculations."""
import pytest

import perftrace
from perftrace.cost import estimate
from perftrace.trace import Op


def op(name, dims, types=None, concrete=None):
    types = types or ["float"] * len(dims)
    return Op(name, 0, 1, 1, {"Input Dims": dims, "Input type": types,
                              "Concrete Inputs": concrete or [""] * len(dims)})


def test_mm():
    c = estimate(op("aten::mm", [[64, 32], [32, 16]]))
    assert c.flops == 2 * 64 * 32 * 16
    assert c.bytes == 4 * (64 * 32 + 32 * 16 + 64 * 16)


def test_addmm_counts_bias():
    c = estimate(op("aten::addmm", [[16], [64, 32], [32, 16]]))
    assert c.flops == 2 * 64 * 32 * 16
    assert c.bytes == 4 * (16 + 64 * 32 + 32 * 16 + 64 * 16)


def test_bmm_and_broadcast_matmul():
    assert estimate(op("aten::bmm", [[8, 4, 5], [8, 5, 6]])).flops == 2 * 8 * 4 * 5 * 6
    # [2, 3, L, E] x [E, S] broadcasts the second operand over the batch.
    assert estimate(op("aten::matmul", [[2, 3, 7, 5], [5, 9]])).flops == 2 * 6 * 7 * 5 * 9
    assert estimate(op("aten::matmul", [[4, 5], [6, 7]])) is None  # K mismatch


def test_linear_with_batch_dims_and_half():
    c = estimate(op("aten::linear", [[2, 10, 768], [3072, 768], [3072]],
                    types=["c10::Half", "c10::Half", "c10::Half"]))
    assert c.flops == 2 * 20 * 768 * 3072
    assert c.bytes == 2 * (20 * 768 + 3072 * 768 + 20 * 3072 + 3072)


def test_conv2d_output_size_from_stride_padding():
    # ResNet stem: 1x3x224x224, 64x3x7x7, stride 2, padding 3 -> 112x112 output.
    c = estimate(op("aten::conv2d", [[1, 3, 224, 224], [64, 3, 7, 7], [], [], [], [], []],
                    concrete=["", "", "", "[2, 2]", "[3, 3]", "[1, 1]", "1"]))
    assert c.flops == 2 * 64 * 112 * 112 * 3 * 7 * 7
    assert c.bytes == 4 * (3 * 224 * 224 + 64 * 3 * 7 * 7 + 64 * 112 * 112)


def test_depthwise_conv_uses_weight_channels():
    c = estimate(op("aten::conv2d", [[1, 32, 10, 10], [32, 1, 3, 3], [32], [], [], [], []],
                    concrete=["", "", "", "[1, 1]", "[1, 1]", "[1, 1]", "32"]))
    assert c.flops == 2 * 32 * 10 * 10 * 1 * 3 * 3


def test_unknown_ops_and_shapes():
    assert estimate(op("aten::fancy_new_op", [[3]])) is None
    assert estimate(op("aten::conv2d", [[1, 3, 4], [8, 3, 3, 3]])) is None


def test_intensity_of_large_and_small_matmul():
    big = estimate(op("aten::mm", [[1024, 1024], [1024, 1024]]))
    assert big.intensity == pytest.approx(2 * 1024**3 / (12 * 1024**2))  # n / 6
    vec = estimate(op("aten::mm", [[1, 1024], [1024, 1024]]))
    assert vec.intensity < 1  # matrix-vector: memory-bound on any CPU


def test_real_trace_conv_matches_formula():
    t = perftrace.load("tests/fixtures/tiny_cnn.json")
    conv = t.roots[0]  # 1x3x16x16, 8x3x3x3, padding 1
    assert estimate(conv).flops == 2 * 8 * 16 * 16 * 3 * 3 * 3


def test_mkldnn_conv_reads_padding_before_stride():
    dims = [[1, 3, 224, 224], [64, 3, 7, 7], [], [], [], [], []]
    a = estimate(op("aten::conv2d", dims, concrete=["", "", "", "[2, 2]", "[3, 3]", "[1, 1]", "1"]))
    b = estimate(op("aten::mkldnn_convolution", dims,
                    concrete=["", "", "", "[3, 3]", "[2, 2]", "[1, 1]", "1"]))
    assert a.flops == b.flops


def test_elementwise_and_broadcast_operand():
    c = estimate(op("aten::add", [[4, 1024], [4, 1024], []]))
    assert (c.flops, c.bytes) == (4096, 3 * 4096 * 4)
    c = estimate(op("aten::add", [[4, 1024], [1024], []]))  # broadcast bias
    assert c.bytes == (2 * 4096 + 1024) * 4
    assert estimate(op("aten::relu_", [[10, 10]])).intensity == pytest.approx(1 / 8)


def test_max_pool_output_size():
    # ResNet: 1x64x112x112, 3x3 kernel, stride 2, padding 1 -> 56x56.
    c = estimate(op("aten::max_pool2d", [[1, 64, 112, 112], [], [], [], [], []],
                    concrete=["", "[3, 3]", "[2, 2]", "[1, 1]", "[1, 1]", "False"]))
    assert c.flops == 64 * 56 * 56 * 9
    assert c.bytes == 4 * 64 * (112 * 112 + 56 * 56)


def test_transposed_convolution():
    # ConvTranspose2d(6, 8, 3, stride=2, padding=1, output_padding=1, groups=2)
    # on 2x6x9x11; Concrete Inputs as recorded by torch 2.16. PyTorch gives a
    # 2x8x18x22 output; each input element feeds a 3x3 patch of 8/2 channels.
    dims = [[2, 6, 9, 11], [6, 4, 3, 3], [8], [], [], [], [], [], []]
    concrete = ["", "", "", "[2, 2]", "[1, 1]", "[1, 1]", "True", "[1, 1]", "2"]
    for name in ("aten::convolution", "aten::_convolution"):
        c = estimate(op(name, dims, concrete=concrete))
        assert c.flops == 2 * 2 * 6 * 9 * 11 * 4 * 3 * 3
        assert c.bytes == 4 * (2 * 6 * 9 * 11 + 6 * 4 * 3 * 3 + 2 * 8 * 18 * 22 + 8)


def test_convolution_not_transposed_matches_conv2d():
    dims = [[1, 3, 224, 224], [64, 3, 7, 7], [], [], [], [], [], [], []]
    a = estimate(op("aten::conv2d", dims, concrete=["", "", "", "[2, 2]", "[3, 3]", "[1, 1]", "1"]))
    b = estimate(op("aten::convolution", dims,
                    concrete=["", "", "", "[2, 2]", "[3, 3]", "[1, 1]", "False", "[0, 0]", "1"]))
    assert (a.flops, a.bytes) == (b.flops, b.bytes)


@pytest.mark.parametrize("h, w, concrete, ho, wo", [
    # Output sizes checked against torch.nn.MaxPool2d.
    (10, 12, ["", "[3, 3]", "[2, 2]", "[1, 1]", "[2, 2]", "True"], 5, 6),   # dilation + ceil
    (10, 12, ["", "[3, 3]", "[2, 2]", "[1, 1]", "[2, 2]", "False"], 4, 5),  # dilation only
    (6, 6, ["", "[3, 3]", "[2, 2]", "[0, 0]", "[1, 1]", "True"], 3, 3),    # ceil only
    (5, 5, ["", "[2, 2]", "[2, 2]", "[1, 1]", "[1, 1]", "True"], 3, 3),    # last window dropped
])
def test_max_pool_dilation_and_ceil_mode(h, w, concrete, ho, wo):
    c = estimate(op("aten::max_pool2d", [[2, 6, h, w], [], [], [], [], []], concrete=concrete))
    k = 9 if concrete[1] == "[3, 3]" else 4
    assert c.flops == 2 * 6 * ho * wo * k
    assert c.bytes == 4 * 2 * 6 * (h * w + ho * wo)


def test_broadcast_output_independent_of_operand_order():
    a = estimate(op("aten::add", [[128], [32, 128], []]))
    b = estimate(op("aten::add", [[32, 128], [128], []]))
    assert (a.flops, a.bytes) == (b.flops, b.bytes) == (4096, 4 * (128 + 4096 + 4096))
    assert estimate(op("aten::mul", [[3, 1], [1, 5]])).flops == 15  # both sides broadcast
    assert estimate(op("aten::add", [[3, 4], [5, 4]])) is None       # incompatible
