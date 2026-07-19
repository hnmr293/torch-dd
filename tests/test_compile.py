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

import torch_dd as dd
from torch_dd import DD, DDTensor, native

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


def _skip_if_unsupported(device):
    if device == "cpu" and shutil.which("g++") is None:
        pytest.skip("cpp compiler required for inductor CPU backend")


def _make(device, seed):
    gen = torch.Generator().manual_seed(seed)
    return rand_dd(2048, gen, -50, 50, device), rand_dd(2048, gen, -50, 50, device)


def _assert_compiled_bitequal(fn, x, y):
    __tracebackhide__ = True
    eager = fn(x.hi, x.lo, y.hi, y.lo)
    compiled = torch.compile(fn, fullgraph=True)
    got = compiled(x.hi, x.lo, y.hi, y.lo)
    for g, e in zip(got, eager):
        assert (g == e).all()


def test_compile_add_bitequal(device):
    _skip_if_unsupported(device)
    x, y = _make(device, 60)

    def fn(xh, xl, yh, yl):
        r = dd.add(DD(xh, xl), DD(yh, yl))
        return r.hi, r.lo

    _assert_compiled_bitequal(fn, x, y)


def test_compile_mul_bitequal(device):
    _skip_if_unsupported(device)
    x, y = _make(device, 61)

    def fn(xh, xl, yh, yl):
        r = dd.mul(DD(xh, xl), DD(yh, yl))
        return r.hi, r.lo

    _assert_compiled_bitequal(fn, x, y)


def test_compile_div_bitequal(device):
    _skip_if_unsupported(device)
    x, y = _make(device, 62)

    def fn(xh, xl, yh, yl):
        r = dd.div(DD(xh, xl), DD(yh, yl))
        return r.hi, r.lo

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
