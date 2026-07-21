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

from torch_dd import core, native

from helpers import (
    ADD_TOL,
    DIV_TOL,
    MUL_TOL,
    assert_close_mp,
    dd_to_mp,
    rand_dd,
    rand_f64,
)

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


def _bits_equal(x, y):
    """Numerically-identical float64 tensors, treating any NaN as equal to
    any NaN.

    Special-value inputs make both backends emit NaN/inf; a plain ``==``
    comparison would report NaN != NaN and mask real parity, so accept a NaN
    wherever the reference has one. NaN *payloads* and the sign of zero are
    not part of a DD value's meaning (+0.0 and -0.0 in the lo word denote the
    same number), so ``==`` (not a raw bit compare) is the right notion of
    backend parity — it treats -0.0 == 0.0 and only flags genuine value
    divergence.
    """
    both_nan = torch.isnan(x) & torch.isnan(y)
    return (both_nan | (x == y)).all()


def _assert_dd_bitequal_special(a, b, msg=""):
    """Bit-equality that tolerates matching NaN slots (for inf/nan operands)."""
    __tracebackhide__ = True
    assert _bits_equal(a.hi, b.hi) and _bits_equal(a.lo, b.lo), msg


BINARY_OPS = [core.add, core.sub, core.mul, core.div]
UNARY_OPS = [core.neg, core.abs]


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
    x = core.abs(rand_dd(512, gen, -100, 100, device))
    refs = [mpmath.sqrt(v) for v in dd_to_mp(x)]
    assert_close_mp(core.sqrt(x), refs, 2.0**-100)


def test_scalar_variants_bitequal_python(device, force_python):
    x, _ = _pair(512, 72, device)
    gen = torch.Generator().manual_seed(73)
    d = rand_f64(512, gen, -100, 100).to(device)
    native.enable(False)
    ref_add = core.add_d(x, d)
    ref_mul = core.mul_d(x, d)
    native.enable(True)
    _assert_dd_bitequal(core.add_d(x, d), ref_add)
    _assert_dd_bitequal(core.mul_d(x, d), ref_mul)


def test_comparisons_match_python(device, force_python):
    x, y = _pair(512, 74, device)
    # Force some exact hi ties so the lo comparison path is exercised.
    y = core._DD(
        torch.where(torch.arange(512, device=device) % 3 == 0, x.hi, y.hi), y.lo
    )
    for op in [core.eq, core.ne, core.lt, core.le, core.gt, core.ge]:
        native.enable(False)
        ref = op(x, y)
        native.enable(True)
        assert (op(x, y) == ref).all()


def test_top_binade_and_directed_cases(device, force_python):
    # DBL_MAX-band operands: the FMA path needs no split, the reference uses
    # the guarded Dekker split; both must produce the identical exact result.
    dbl_max = 1.7976931348623157e308
    a = core.from_tensor(
        torch.tensor(
            [dbl_max, -dbl_max, 1e300, 6.7e299], dtype=torch.float64, device=device
        )
    )
    b = core.from_tensor(
        torch.tensor([2.0**-30, 0.5, 3.5e-9, 2.0], dtype=torch.float64, device=device)
    )
    native.enable(False)
    ref = core.mul(a, b)
    native.enable(True)
    _assert_dd_bitequal(core.mul(a, b), ref)


def test_accuracy_vs_mpmath_native(device):
    # Independent accuracy check that does not rely on the python reference.
    x, y = _pair(256, 75, device)
    for op, tol in [(core.add, ADD_TOL), (core.mul, MUL_TOL), (core.div, DIV_TOL)]:
        refs = [
            {
                core.add: lambda a, b: a + b,
                core.mul: lambda a, b: a * b,
                core.div: lambda a, b: a / b,
            }[op](a, b)
            for a, b in zip(dd_to_mp(x), dd_to_mp(y))
        ]
        assert_close_mp(op(x, y), refs, tol)


def test_sum_native_accuracy(device):
    gen = torch.Generator().manual_seed(76)
    x = rand_dd(4097, gen, 0, 30, device)
    x = core.abs(x)
    ref = sum(dd_to_mp(x), mpmath.mpf(0))
    # Sequential-chunk accumulation: allow an O(n * 2**-105) bound.
    val = dd_to_mp(core.sum(x))[0]
    assert abs((val - ref) / ref) <= 4097 * 2.0**-105


def test_mm_native_accuracy(device):
    gen = torch.Generator().manual_seed(77)
    k = 96
    a_flat = rand_dd(4 * k, gen, -10, 10, device)
    b_flat = rand_dd(k * 3, gen, -10, 10, device)
    a = core._DD(a_flat.hi.reshape(4, k), a_flat.lo.reshape(4, k))
    b = core._DD(b_flat.hi.reshape(k, 3), b_flat.lo.reshape(k, 3))
    c = core.mm(a, b)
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


# --------------------------------------------------------------- special values


# 異常系 operands: inf/nan/signed zero exercised through every elementwise
# kernel. hi and lo are kept consistent (lo = 0 for the non-finite entries) so
# the pair is a legitimate DD; the point is that the native kernel and the
# pure-torch reference must agree bit-for-bit (NaN slots matching) on how the
# special value propagates, because both share the same guarded EFT order.
_SPECIAL_HI = [
    float("inf"),
    float("-inf"),
    float("nan"),
    0.0,
    -0.0,
    1.5,
    -3.25,
    float("inf"),
    float("-inf"),
    2.0,
    float("nan"),
    1e308,
]
_SPECIAL_LO = [
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    2.0**-54,
    -3.25 * 2.0**-55,
    0.0,
    0.0,
    2.0**-53,
    0.0,
    1e308 * 2.0**-55,
]


def _special_dd(device):
    return core._DD(
        torch.tensor(_SPECIAL_HI, dtype=torch.float64, device=device),
        torch.tensor(_SPECIAL_LO, dtype=torch.float64, device=device),
    )


def test_binary_special_values_bitequal_python(device, force_python):
    # 異常系: every pairwise combination of inf/-inf/nan/+-0/finite must
    # propagate identically through the native and python binary kernels.
    a = _special_dd(device)
    n = a.hi.numel()
    # All ordered pairs (i, j): tile a against a rolled copy so each element
    # of a meets every element of a.
    ai = core._DD(a.hi.repeat_interleave(n), a.lo.repeat_interleave(n))
    aj = core._DD(a.hi.repeat(n), a.lo.repeat(n))
    for op in BINARY_OPS:
        native.enable(False)
        ref = op(ai, aj)
        native.enable(True)
        got = op(ai, aj)
        _assert_dd_bitequal_special(got, ref, str(op))


def test_scalar_special_values_bitequal_python(device, force_python):
    # 異常系: add_d / mul_d with inf/nan/+-0 scalars against special DDs.
    a = _special_dd(device)
    n = a.hi.numel()
    ai = core._DD(a.hi.repeat_interleave(n), a.lo.repeat_interleave(n))
    d = a.hi.repeat(n).contiguous()
    for op in (core.add_d, core.mul_d):
        native.enable(False)
        ref = op(ai, d)
        native.enable(True)
        got = op(ai, d)
        _assert_dd_bitequal_special(got, ref, str(op))


def test_unary_special_values_bitequal_python(device, force_python):
    # 異常系: neg / abs on inf/nan/+-0.
    a = _special_dd(device)
    for op in UNARY_OPS:
        native.enable(False)
        ref = op(a)
        native.enable(True)
        got = op(a)
        _assert_dd_bitequal_special(got, ref, str(op))


def test_sqrt_special_values_bitequal_python(device, force_python):
    # 異常系: sqrt of +-0, negative, +inf, nan. The native seed (std::sqrt)
    # and the python seed (torch.sqrt) agree exactly on these exceptional
    # inputs (the 1-ulp seed discrepancy only affects generic positive
    # values), so bit-equality including matching NaN slots is required here.
    x = core._DD(
        torch.tensor(
            [0.0, -0.0, -1.0, -4.0, float("inf"), float("nan")],
            dtype=torch.float64,
            device=device,
        ),
        torch.zeros(6, dtype=torch.float64, device=device),
    )
    native.enable(False)
    ref = core.sqrt(x)
    native.enable(True)
    got = core.sqrt(x)
    _assert_dd_bitequal_special(got, ref)


def test_add_inf_matches_ieee(device):
    # 異常系 (spec, not just parity): the guarded add/add_d fall back to the
    # IEEE double sum when the hi sum is non-finite, so inf/nan propagate as
    # they would in plain float64 and the lo component is cleared. Verified
    # against torch's own float64 addition rather than the other backend.
    ah = torch.tensor(
        [float("inf"), float("inf"), float("-inf"), 1.0, float("nan")],
        dtype=torch.float64,
        device=device,
    )
    bh = torch.tensor(
        [1.0, float("-inf"), float("-inf"), float("inf"), 2.0],
        dtype=torch.float64,
        device=device,
    )
    x = core._DD(ah, torch.zeros_like(ah))
    y = core._DD(bh, torch.zeros_like(bh))
    r = core.add(x, y)
    ieee = ah + bh
    assert _bits_equal(r.hi, ieee)
    assert (r.lo == 0).all()
    # Scalar variant takes the same guarded path.
    r_d = core.add_d(x, bh)
    assert _bits_equal(r_d.hi, ieee)
    assert (r_d.lo == 0).all()


# --------------------------------------------------------------- boundary values


def _boundary_pair(device):
    """DD operands whose hi parts straddle the internal split()/scale/binade
    thresholds, paired with multipliers that keep products finite so the exact
    (p, e) transform (native fma vs python Dekker split) can be bit-compared."""
    dbl_max = 1.7976931348623157e308
    split_thr = 6.69692879491417e299  # 2**996, split()'s overflow guard
    band_edge = (1.0 - 2.0**-27) * 2.0**1023 * 2.0  # top-binade fix-up band
    tiny = 2.0**-1000  # small normal, exercises the div subnormal-scale clamp
    a_hi = torch.tensor(
        [
            dbl_max,
            -dbl_max,
            band_edge,
            -band_edge,
            split_thr,
            1.0000001 * split_thr,
            1e300,
            -6.7e299,
            tiny,
            -tiny,
            2.0**-1022,
            5e-324,  # subnormal hi
        ],
        dtype=torch.float64,
        device=device,
    )
    # lo kept within ulp(hi)/2 (0 where hi is already at the representable edge).
    a_lo = torch.where(
        a_hi.abs() < 1e307,
        a_hi * 2.0**-54,
        torch.zeros_like(a_hi),
    )
    b_hi = torch.tensor(
        [
            2.0**-40,
            0.5,
            2.0**-30,
            3.0,
            7.5e-9,
            2.0,
            -1.25e-4,
            2.0,
            2.0**60,
            -4.0,
            1.5,
            2.0**80,
        ],
        dtype=torch.float64,
        device=device,
    )
    b_lo = b_hi * 2.0**-55
    return (
        core.from_hilo(a_hi, a_lo),
        core.from_hilo(b_hi, b_lo),
    )


def test_binary_boundary_bitequal_python(device, force_python):
    # 境界値: DBL_MAX-band, split threshold (2**996), top-binade fix-up band,
    # and subnormal-hi operands through every binary kernel. The FMA path
    # (native) and the guarded Dekker split (python) must yield the identical
    # exact result.
    x, y = _boundary_pair(device)
    for op in BINARY_OPS:
        native.enable(False)
        ref = op(x, y)
        native.enable(True)
        got = op(x, y)
        _assert_dd_bitequal_special(got, ref, str(op))


def test_scalar_boundary_bitequal_python(device, force_python):
    # 境界値: add_d / mul_d across the same split/scale/binade thresholds.
    x, y = _boundary_pair(device)
    d = y.hi.contiguous()
    for op in (core.add_d, core.mul_d):
        native.enable(False)
        ref = op(x, d)
        native.enable(True)
        got = op(x, d)
        _assert_dd_bitequal_special(got, ref, str(op))


def test_div_subnormal_scale_bitequal_python(device, force_python):
    # 境界値: div pre-scales operands by a power of two taken from y.hi's
    # exponent (native dd_div_scale / python bit path), clamped so the scale
    # stays normal for subnormal or tiny y. Exercise both a subnormal and a
    # DBL_MAX-band denominator; the two backends must agree bit-for-bit
    # (device-selected algorithm: CUDA reciprocal, CPU long division).
    # Numerators are O(1) so the scaled quotient stays finite (the point is the
    # power-of-two scale clamp for tiny/DBL_MAX-band y, not intermediate
    # overflow); den spans subnormal, tiny-normal, and DBL_MAX-band magnitudes.
    num_hi = torch.tensor(
        [1.0, -2.5, 3.0, 7.0, -5.0, 1.0],
        dtype=torch.float64,
        device=device,
    )
    den_hi = torch.tensor(
        [2.0**-1022, 5e-324, 2.0**-1000, 1.7976931348623157e308, 1e300, 2.0**-1074],
        dtype=torch.float64,
        device=device,
    )
    x = core.from_hilo(num_hi, num_hi * 2.0**-54)
    y = core.from_hilo(den_hi, torch.zeros_like(den_hi))
    native.enable(False)
    ref = core.div(x, y)
    native.enable(True)
    got = core.div(x, y)
    _assert_dd_bitequal_special(got, ref)


def test_sqrt_boundary_accuracy_native(device):
    # 境界値: sqrt of very large and subnormal operands, checked against
    # mpmath (no bit-compare: the f64 sqrt seed differs by up to 1 ulp).
    # Operands within a rounding step of DBL_MAX are excluded on purpose:
    # sqrt's Newton residual squares the seed, so sqrt(x) for x >= DBL_MAX *
    # (1 - 2**-52) overflows to inf (a documented domain limit, not tested
    # here). 2**1020 is the largest binade whose seed square stays finite.
    hi = torch.tensor(
        [2.0**1020, 1e300, 2.0**-1000, 2.0**-1040],
        dtype=torch.float64,
        device=device,
    )
    x = core.from_hilo(
        hi, torch.where(hi > 1e-290, hi * 2.0**-54, torch.zeros_like(hi))
    )
    refs = [mpmath.sqrt(v) for v in dd_to_mp(x)]
    # sqrt(2**-1040) ~ 2**-520 keeps lo normal, so full DD accuracy holds; the
    # boundary is the operand magnitude, not the result.
    assert_close_mp(core.sqrt(x), refs, 2.0**-100)


def test_accuracy_vs_mpmath_native_boundary(device):
    # 境界値 accuracy (independent of the python reference): products and
    # quotients of split-threshold-band operands must still meet the DD
    # relative-error bounds. |a| > 2**996 (~6.7e299) drives split()'s scaling
    # branch; b is kept in [0.5, 2] so both a*b and a/b stay finite and normal
    # (DBL_MAX-band operands cannot satisfy both directions at once and are
    # accuracy-tested through two_prod in test_eft; here they are covered
    # bit-for-bit by the parity tests, which do not depend on exactness).
    a_hi = torch.tensor(
        [
            1e300,
            -1e300,
            6.7e299,
            -6.7e299,
            6.69692879491417e299,
            1.5e300,
            -8e299,
            9e299,
        ],
        dtype=torch.float64,
        device=device,
    )
    a_lo = a_hi * 2.0**-55
    b_hi = torch.tensor(
        [2.0, 0.5, 1.5, -0.75, 1.25, -2.0, 0.5, 1.9],
        dtype=torch.float64,
        device=device,
    )
    b_lo = b_hi * 2.0**-55
    x = core.from_hilo(a_hi, a_lo)
    y = core.from_hilo(b_hi, b_lo)
    for op, tol in [(core.mul, MUL_TOL), (core.div, DIV_TOL)]:
        f = {core.mul: lambda a, b: a * b, core.div: lambda a, b: a / b}[op]
        refs = [f(a, b) for a, b in zip(dd_to_mp(x), dd_to_mp(y))]
        # Every true result here is finite with a normal hi and lo by
        # construction (lo ~ result * 2**-53 stays above 2**-1022).
        for r in refs:
            assert 1e-290 < abs(r) < 1e307
        assert_close_mp(op(x, y), refs, tol)
