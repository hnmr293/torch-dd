"""Native (C++/CUDA) backend tests.

Elementwise DD operations are compared bit-for-bit against the pure-torch
reference implementation: both the FMA-based and the Dekker-split two_prod
compute the mathematically identical (p, e) pair, so exact agreement is
required (outside the subnormal error-term regime, which the generators
avoid). Two exceptions are checked against mpmath bounds instead:
reductions (sum, mm) accumulate in a different order, and sqrt seeds its
Newton step with the backend's float64 sqrt primitive — torch.sqrt on CPU
is not correctly rounded and can differ from std::sqrt by 1 ulp, which
shows up as a 1-ulp difference in the lo component.
"""

import mpmath
import pytest
import torch

import torch_dd as dd
from torch_dd import native

from helpers import ADD_TOL, DIV_TOL, MUL_TOL, assert_close_mp, dd_to_mp, rand_dd, rand_f64

pytestmark = pytest.mark.skipif(
    not native.is_available(), reason="native extension is not built"
)


@pytest.fixture
def force_python():
    prev = native.is_enabled()
    native.enable(False)
    try:
        yield
    finally:
        native.enable(prev)


def _pair(n, seed, device, emin=-100, emax=100):
    gen = torch.Generator().manual_seed(seed)
    return rand_dd(n, gen, emin, emax, device), rand_dd(n, gen, emin, emax, device)


def _assert_dd_bitequal(a, b):
    __tracebackhide__ = True
    assert (a.hi == b.hi).all() and (a.lo == b.lo).all()


BINARY_OPS = [dd.add, dd.sub, dd.mul, dd.div]
UNARY_OPS = [dd.neg, dd.abs]


def test_binary_ops_bitequal_python(device, force_python):
    x, y = _pair(512, 70, device)
    for op in BINARY_OPS:
        native.enable(False)
        ref = op(x, y)
        native.enable(True)
        got = op(x, y)
        _assert_dd_bitequal(got, ref)


def test_unary_bitequal_python(device, force_python):
    x, _ = _pair(512, 71, device)
    for op in UNARY_OPS:
        native.enable(False)
        ref = op(x)
        native.enable(True)
        got = op(x)
        _assert_dd_bitequal(got, ref)


def test_sqrt_accuracy_native(device):
    # No bit-comparison against the python backend here: its torch.sqrt
    # Newton seed is 1 ulp off the correctly rounded std::sqrt for ~1% of
    # inputs on CPU. Verify against mpmath directly instead.
    gen = torch.Generator().manual_seed(71)
    x = dd.abs(rand_dd(512, gen, -100, 100, device))
    refs = [mpmath.sqrt(v) for v in dd_to_mp(x)]
    assert_close_mp(dd.sqrt(x), refs, 2.0**-100)


def test_scalar_variants_bitequal_python(device, force_python):
    x, _ = _pair(512, 72, device)
    gen = torch.Generator().manual_seed(73)
    d = rand_f64(512, gen, -100, 100).to(device)
    native.enable(False)
    ref_add = dd.add_d(x, d)
    ref_mul = dd.mul_d(x, d)
    native.enable(True)
    _assert_dd_bitequal(dd.add_d(x, d), ref_add)
    _assert_dd_bitequal(dd.mul_d(x, d), ref_mul)


def test_comparisons_match_python(device, force_python):
    x, y = _pair(512, 74, device)
    # Force some exact hi ties so the lo comparison path is exercised.
    y = dd.DD(torch.where(torch.arange(512, device=device) % 3 == 0, x.hi, y.hi), y.lo)
    for op in [dd.eq, dd.ne, dd.lt, dd.le, dd.gt, dd.ge]:
        native.enable(False)
        ref = op(x, y)
        native.enable(True)
        assert (op(x, y) == ref).all()


def test_top_binade_and_directed_cases(device, force_python):
    # DBL_MAX-band operands: the FMA path needs no split, the reference uses
    # the guarded Dekker split; both must produce the identical exact result.
    dbl_max = 1.7976931348623157e308
    a = dd.from_tensor(
        torch.tensor([dbl_max, -dbl_max, 1e300, 6.7e299], dtype=torch.float64, device=device)
    )
    b = dd.from_tensor(
        torch.tensor([2.0**-30, 0.5, 3.5e-9, 2.0], dtype=torch.float64, device=device)
    )
    native.enable(False)
    ref = dd.mul(a, b)
    native.enable(True)
    _assert_dd_bitequal(dd.mul(a, b), ref)


def test_accuracy_vs_mpmath_native(device):
    # Independent accuracy check that does not rely on the python reference.
    x, y = _pair(256, 75, device)
    for op, tol in [(dd.add, ADD_TOL), (dd.mul, MUL_TOL), (dd.div, DIV_TOL)]:
        refs = [
            {dd.add: lambda a, b: a + b, dd.mul: lambda a, b: a * b, dd.div: lambda a, b: a / b}[op](a, b)
            for a, b in zip(dd_to_mp(x), dd_to_mp(y))
        ]
        assert_close_mp(op(x, y), refs, tol)


def test_sum_native_accuracy(device):
    gen = torch.Generator().manual_seed(76)
    x = rand_dd(4097, gen, 0, 30, device)
    x = dd.abs(x)
    ref = sum(dd_to_mp(x), mpmath.mpf(0))
    # Sequential-chunk accumulation: allow an O(n * 2**-105) bound.
    val = dd_to_mp(dd.sum(x))[0]
    assert abs((val - ref) / ref) <= 4097 * 2.0**-105


def test_mm_native_accuracy(device):
    gen = torch.Generator().manual_seed(77)
    k = 96
    a_flat = rand_dd(4 * k, gen, -10, 10, device)
    b_flat = rand_dd(k * 3, gen, -10, 10, device)
    a = dd.DD(a_flat.hi.reshape(4, k), a_flat.lo.reshape(4, k))
    b = dd.DD(b_flat.hi.reshape(k, 3), b_flat.lo.reshape(k, 3))
    c = dd.mm(a, b)
    a_mp = [[v for v in row] for row in _to_rows(a)]
    b_mp = _to_rows(b)
    vals = dd_to_mp(c)
    idx = 0
    for i in range(4):
        for j in range(3):
            terms = [a_mp[i][kk] * b_mp[kk][j] for kk in range(k)]
            ref = sum(terms, mpmath.mpf(0))
            bound = 2 * k * 2.0**-105 * float(sum(abs(t) for t in terms))
            assert abs(float(vals[idx] - ref)) <= bound
            idx += 1


def _to_rows(x):
    his = x.hi.cpu().tolist()
    los = x.lo.cpu().tolist()
    return [
        [mpmath.mpf(h) + mpmath.mpf(l) for h, l in zip(rh, rl)]
        for rh, rl in zip(his, los)
    ]
