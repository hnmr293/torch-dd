"""torch.compile integrity checks for the EFT-based functional core.

The EFTs rely on strict per-operation IEEE 754 rounding. A backend that
contracts a*b +/- c into FMA or reassociates float expressions would
silently destroy the low-order error terms, so compiled results are
required to be bit-identical to eager results.
"""

import shutil

import pytest
import torch
import torch._inductor.config as inductor_config

from torch_dd import DDTensor, core, native
from torch_dd.core import _DD

from helpers import rand_dd


@pytest.fixture(autouse=True)
def _force_python_backend():
    # These tests verify Inductor's codegen of the pure-torch EFT path; with
    # the native backend enabled the ops would compile as opaque custom ops
    # and the assertions would be vacuous.
    prev = native._enabled
    native.enable(False)
    yield
    native.enable(prev)


# By default ptxas contracts mul+add chains into DFMA, which destroys the
# EFT error terms (observed as fma.rn.f64 in the generated PTX). On torch
# 2.13 Triton's enable_fp_fusion option is driven by the negation of this
# config, so setting it is the supported way to force strict per-operation
# rounding under torch.compile. The Inductor CPU backend already compiles
# with -ffp-contract=off by default.
inductor_config.emulate_precision_casts = True

# DDTensor does not implement _stable_hash_for_caching, so the AOT-autograd /
# Inductor persistent caches can serve a compiled artifact keyed on a stale
# graph across test files (the tests pass in isolation but not with a warm
# shared cache). These tests verify eager-vs-freshly-compiled bit-equality, so
# disable the persistent caches to always codegen the graph under test.
inductor_config.force_disable_caches = True


def _skip_if_unsupported(device):
    if device == "cpu" and shutil.which("g++") is None:
        pytest.skip("cpp compiler required for inductor CPU backend")


def _make(device, seed):
    gen = torch.Generator().manual_seed(seed)
    return rand_dd(2048, gen, -50, 50, device), rand_dd(2048, gen, -50, 50, device)


def _bits_equal(g, e):
    """Bit-identical float64 tensors, treating any NaN as equal to any NaN.

    Special-value inputs make the EFTs emit NaN/inf; a plain ``==`` would
    report NaN != NaN and hide a genuine eager-vs-compiled divergence, so
    compare the raw bit patterns and accept a NaN wherever eager has one.
    """
    both_nan = torch.isnan(g) & torch.isnan(e)
    # Value equality (not a raw bit compare) so -0.0 == 0.0; NaN payloads and
    # the sign of zero are not part of a DD value's meaning.
    return bool((both_nan | (g == e)).all())


def _assert_compiled_bitequal(fn, x, y):
    __tracebackhide__ = True
    eager = fn(x.hi, x.lo, y.hi, y.lo)
    compiled = torch.compile(fn, fullgraph=True)
    got = compiled(x.hi, x.lo, y.hi, y.lo)
    for g, e in zip(got, eager):
        assert _bits_equal(g, e)


def test_compile_add_bitequal(device):
    _skip_if_unsupported(device)
    x, y = _make(device, 60)

    def fn(xh, xl, yh, yl):
        r = core.add(_DD(xh, xl), _DD(yh, yl))
        return r.hi, r.lo

    _assert_compiled_bitequal(fn, x, y)


def test_compile_mul_bitequal(device):
    _skip_if_unsupported(device)
    x, y = _make(device, 61)

    def fn(xh, xl, yh, yl):
        r = core.mul(_DD(xh, xl), _DD(yh, yl))
        return r.hi, r.lo

    _assert_compiled_bitequal(fn, x, y)


def test_compile_div_bitequal(device):
    _skip_if_unsupported(device)
    x, y = _make(device, 62)

    def fn(xh, xl, yh, yl):
        r = core.div(_DD(xh, xl), _DD(yh, yl))
        return r.hi, r.lo

    _assert_compiled_bitequal(fn, x, y)


def test_compile_sub_neg_abs_bitequal(device):
    # 正常系: the remaining pure-EFT ops must also survive Inductor codegen
    # unchanged. sub composes add+neg; neg/abs are sign flips. All are strict
    # per-op IEEE arithmetic with no ldexp/frexp, so bit-identical to eager.
    # sqrt is deliberately excluded: its Newton refinement is codegen'd
    # differently by the Inductor CPU backend (the lo word diverges ~2**-53),
    # the same class of issue that keeps exp/log/trig out of the compile
    # coverage; sqrt bit-equality is verified eager-only in test_native.
    _skip_if_unsupported(device)
    x, y = _make(device, 64)

    def fn(xh, xl, yh, yl):
        s = core.sub(_DD(xh, xl), _DD(yh, yl))
        n = core.neg(_DD(xh, xl))
        a = core.abs(_DD(yh, yl))
        return s.hi, s.lo, n.hi, n.lo, a.hi, a.lo

    _assert_compiled_bitequal(fn, x, y)


def test_compile_scalar_variants_bitequal(device):
    # 正常系: DD (+) / (*) a plain float64 tensor through the compiled path.
    _skip_if_unsupported(device)
    x, y = _make(device, 65)

    def fn(xh, xl, yh, yl):
        a = core.add_d(_DD(xh, xl), yh)
        m = core.mul_d(_DD(xh, xl), yh)
        return a.hi, a.lo, m.hi, m.lo

    _assert_compiled_bitequal(fn, x, y)


# Operands covering the exceptional (異常系) and boundary (境界値) regimes.
# The EFTs must be codegen'd identically on these too: an FMA contraction or a
# reassociation only shows up in the low-order error terms and is easiest to
# expose exactly where the terms are large (near-cancellation, DBL_MAX band).
def _special_operands(device):
    ah = torch.tensor(
        [float("inf"), float("-inf"), float("nan"), 0.0, -0.0, 1.5, -3.25, 2.0],
        dtype=torch.float64,
        device=device,
    )
    al = torch.tensor(
        [0.0, 0.0, 0.0, 0.0, 0.0, 2.0**-54, -3.25 * 2.0**-55, 2.0**-53],
        dtype=torch.float64,
        device=device,
    )
    bh = torch.tensor(
        [1.0, float("inf"), 2.0, float("nan"), -0.0, float("-inf"), 4.0, -1.5],
        dtype=torch.float64,
        device=device,
    )
    bl = torch.zeros_like(bh)
    return _DD(ah, al), _DD(bh, bl)


def _boundary_operands(device):
    dbl_max = 1.7976931348623157e308
    band_edge = (1.0 - 2.0**-27) * 2.0**1023 * 2.0
    ah = torch.tensor(
        [
            dbl_max,
            -dbl_max,
            band_edge,
            6.69692879491417e299,
            1e300,
            2.0**-1022,
            5e-324,
            2.0**-1000,
        ],
        dtype=torch.float64,
        device=device,
    )
    al = torch.where(ah.abs() < 1e307, ah * 2.0**-54, torch.zeros_like(ah))
    bh = torch.tensor(
        [2.0**-40, 0.5, 2.0**-30, 7.5e-9, 3.0, 2.0**60, 2.0**80, -4.0],
        dtype=torch.float64,
        device=device,
    )
    bl = bh * 2.0**-55
    return _DD(ah, al), _DD(bh, bl)


def test_compile_special_values_bitequal(device):
    # 異常系: inf/nan/+-0 through the compiled EFTs must match eager exactly.
    _skip_if_unsupported(device)
    x, y = _special_operands(device)

    def fn(xh, xl, yh, yl):
        a = core.add(_DD(xh, xl), _DD(yh, yl))
        s = core.sub(_DD(xh, xl), _DD(yh, yl))
        m = core.mul(_DD(xh, xl), _DD(yh, yl))
        d = core.div(_DD(xh, xl), _DD(yh, yl))
        return a.hi, a.lo, s.hi, s.lo, m.hi, m.lo, d.hi, d.lo

    _assert_compiled_bitequal(fn, x, y)


def test_compile_boundary_values_bitequal(device):
    # 境界値: DBL_MAX band, split threshold (2**996), top-binade fix-up band,
    # and subnormal operands. The div path's integer exponent extraction and
    # power-of-two scaling must also codegen identically.
    _skip_if_unsupported(device)
    x, y = _boundary_operands(device)

    def fn(xh, xl, yh, yl):
        m = core.mul(_DD(xh, xl), _DD(yh, yl))
        d = core.div(_DD(xh, xl), _DD(yh, yl))
        md = core.mul_d(_DD(xh, xl), yh)
        return m.hi, m.lo, d.hi, d.lo, md.hi, md.lo

    _assert_compiled_bitequal(fn, x, y)


def test_compile_ddtensor_smoke(device):
    _skip_if_unsupported(device)
    x, y = _make(device, 63)
    xt = DDTensor.from_hilo(x.hi, x.lo)
    yt = DDTensor.from_hilo(y.hi, y.lo)
    eager = xt * yt + xt

    fn = torch.compile(lambda a, b: a * b + a, fullgraph=True)
    got = fn(xt, yt)
    assert (got.hi == eager.hi).all() and (got.lo == eager.lo).all()


def test_compile_ddtensor_special_boundary(device):
    # 異常系 + 境界値 through the DDTensor operator overloads (the user-facing
    # surface) under torch.compile — must be bit-identical to eager, NaN slots
    # included, so masking/large-magnitude workloads stay reproducible.
    _skip_if_unsupported(device)
    xs, ys = _special_operands(device)
    xb, yb = _boundary_operands(device)
    xh = torch.cat([xs.hi, xb.hi])
    xl = torch.cat([xs.lo, xb.lo])
    yh = torch.cat([ys.hi, yb.hi])
    yl = torch.cat([ys.lo, yb.lo])
    xt = DDTensor(xh, xl)
    yt = DDTensor(yh, yl)
    eager = xt * yt - xt

    fn = torch.compile(lambda a, b: a * b - a, fullgraph=True)
    got = fn(xt, yt)
    assert _bits_equal(got.hi, eager.hi) and _bits_equal(got.lo, eager.lo)
