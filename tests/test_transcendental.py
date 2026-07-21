"""Accuracy tests for the transcendental DD functions against mpmath.

The constants module is verified value-by-value first, so a transcription
error in the generated hex pairs cannot survive the suite.
"""

import mpmath
import pytest
import torch

from torch_dd import DDTensor, core, dd_const, mathfn

from helpers import assert_close_mp, dd_to_mp, rand_dd

mpmath.mp.prec = 256

TOL = 2.0**-100
# Trig argument reduction loses |x| * 2**-106 absolutely, so large
# arguments are checked with an argument-scaled bound.
TRIG_TOL = 2.0**-100


# ---------------------------------------------------------------- constants


def _check_pair(pair, ref):
    __tracebackhide__ = True
    v = mpmath.mpf(pair[0]) + mpmath.mpf(pair[1])
    if ref == 0:
        assert v == 0
    else:
        assert abs((v - ref) / ref) <= 2.0**-104


def test_constants_match_mpmath():
    _check_pair(dd_const.LN2, mpmath.ln(2))
    _check_pair(dd_const.TWO_PI, 2 * mpmath.pi)
    _check_pair(dd_const.PI_OVER_2, mpmath.pi / 2)
    _check_pair(dd_const.PI_OVER_16, mpmath.pi / 16)
    _check_pair(dd_const.INV_TWO_PI, 1 / (2 * mpmath.pi))
    for k in range(5):
        _check_pair(dd_const.SIN_PI16[k], mpmath.sin(k * mpmath.pi / 16))
        _check_pair(dd_const.COS_PI16[k], mpmath.cos(k * mpmath.pi / 16))
    for i in range(21):
        _check_pair(dd_const.INV_FACT[i], 1 / mpmath.factorial(i))


# ---------------------------------------------------------------- helpers


def _rand(n, seed, device, emin, emax):
    gen = torch.Generator().manual_seed(seed)
    return rand_dd(n, gen, emin, emax, device)


def _uniform(n, seed, device, lo, hi):
    gen = torch.Generator().manual_seed(seed)
    u = torch.rand(n, generator=gen, dtype=torch.float64) * (hi - lo) + lo
    tail = u * (torch.rand(n, generator=gen, dtype=torch.float64) - 0.5) * 2.0**-52
    return core.from_hilo(u.to(device), tail.to(device))


# ---------------------------------------------------------------- exp / log


def test_exp_accuracy(device):
    x = _uniform(256, 130, device, -30.0, 30.0)
    refs = [mpmath.exp(v) for v in dd_to_mp(x)]
    assert_close_mp(mathfn.exp(x), refs, TOL)


def test_exp_large_args(device):
    # The reduction constant ln2 carries a 2**-108 representation error
    # that scales with m ~ |x|/ln2, so ~2**-98 is the theoretical floor at
    # |x| ~ 700 (same profile as the QD library). x >= -670 keeps the lo
    # component of the result out of the subnormal range.
    x = _uniform(128, 131, device, -670.0, 709.0)
    refs = [mpmath.exp(v) for v in dd_to_mp(x)]
    assert_close_mp(mathfn.exp(x), refs, 2.0**-95)


def test_exp_subnormal_lo_degradation(device):
    # exp(-700) ~ 2**-1010: its lo component (~2**-1063) is subnormal, so
    # DD precision degrades to ~64 bits there — the documented DD
    # representation limit, not an algorithm property.
    x = core.from_tensor(torch.full((1,), -700.0, dtype=torch.float64, device=device))
    ref = mpmath.exp(mpmath.mpf(-700))
    assert_close_mp(mathfn.exp(x), [ref], 2.0**-60)


def test_exp_edges(device):
    x = core.from_tensor(
        torch.tensor([0.0, 1000.0, -1000.0], dtype=torch.float64, device=device)
    )
    r = mathfn.exp(x)
    assert r.hi[0] == 1.0 and r.lo[0] == 0.0
    assert torch.isinf(r.hi[1]) and r.hi[1] > 0
    assert r.hi[2] == 0.0


def test_exp_special_values(device):
    # 異常系: exp(-inf) = 0 (rescued by the underflow guard x < -746) and
    # exp(nan) = nan both hold cleanly.
    x = core.from_tensor(
        torch.tensor([-torch.inf, torch.nan], dtype=torch.float64, device=device)
    )
    r = mathfn.exp(x)
    assert r.hi[0] == 0.0 and r.lo[0] == 0.0
    assert torch.isnan(r.hi[1])


def test_exp_positive_infinity(device):
    # 異常系: the IEEE-correct value is exp(+inf) = +inf.
    #
    # FLAGGED FOR TRIAGE: unlike exp(1000) (which overflows a finite series
    # to inf and passes today), a genuinely infinite argument makes the
    # reduced r = x - m*ln2 = inf, and the first core.mul(r, r) contaminates
    # the DD error term through two_prod(inf, inf) = (inf, nan), so the
    # series poisons to nan with no underflow guard to rescue the positive
    # side. This asserts the mathematically correct +inf; a nan result is an
    # implementation gap to fix in src, not a reason to weaken the test.
    x = core.from_tensor(torch.tensor([torch.inf], dtype=torch.float64, device=device))
    r = mathfn.exp(x)
    assert torch.isinf(r.hi[0]) and r.hi[0] > 0


def test_exp_underflow_boundary(device):
    # 境界値: the underflow guard fires for x < _EXP_UNDERFLOW = -746.0,
    # returning an exact zero. Just above the cutoff the true value is a
    # tiny subnormal (~2**-1076), so the hi word rounds to 0.0 there too,
    # but the branch itself is not yet taken. -745.0 keeps some subnormal
    # magnitude; -747.0 is unconditionally flushed to exact 0.
    x = core.from_tensor(
        torch.tensor([-745.0, -746.0, -747.0], dtype=torch.float64, device=device)
    )
    r = mathfn.exp(x)
    # Below the cutoff: guaranteed exact zero (both words).
    assert r.hi[2] == 0.0 and r.lo[2] == 0.0
    # At/above the cutoff the mathematically correct value is nonnegative and
    # below the smallest normal; the result must not be negative or nan.
    for i in (0, 1):
        assert not torch.isnan(r.hi[i])
        assert r.hi[i] >= 0.0


def test_log_accuracy(device):
    x = _rand(256, 132, device, -300, 300)
    x = core.abs(x)
    refs = [mpmath.log(v) for v in dd_to_mp(x)]
    assert_close_mp(mathfn.log(x), refs, TOL)


def test_log_near_one(device):
    # The Newton-on-exp log has an ~2**-133 absolute error floor here, but
    # the result itself is ~2**-40, so the achievable relative error is
    # ~2**-93 (log1p would be needed for better; same behavior as QD).
    one = torch.ones(4, dtype=torch.float64, device=device)
    x = core.from_hilo(one, torch.full_like(one, 2.0**-40))
    ref = mpmath.log(1 + mpmath.mpf(2) ** -40)
    assert_close_mp(mathfn.log(x), [ref] * 4, 2.0**-90)


def test_log_edges(device):
    x = core.from_tensor(
        torch.tensor([1.0, 0.0, -1.0], dtype=torch.float64, device=device)
    )
    r = mathfn.log(x)
    assert r.hi[0] == 0.0 and r.lo[0] == 0.0
    assert torch.isinf(r.hi[1]) and r.hi[1] < 0
    assert torch.isnan(r.hi[2])


def test_log_special_values(device):
    # 異常系: log(+inf) = +inf, log(nan) = nan, log(-inf) is a domain error
    # (nan). log of any negative value is nan (the Newton seed torch.log
    # returns nan and no branch overrides it).
    x = core.from_tensor(
        torch.tensor(
            [torch.inf, torch.nan, -torch.inf, -3.5],
            dtype=torch.float64,
            device=device,
        )
    )
    r = mathfn.log(x)
    assert torch.isinf(r.hi[0]) and r.hi[0] > 0 and r.lo[0] == 0.0
    assert torch.isnan(r.hi[1])
    assert torch.isnan(r.hi[2])
    assert torch.isnan(r.hi[3])


def test_exp_log_roundtrip(device):
    # exp's relative error becomes an absolute error of log, so compare
    # against max(1, |x|) rather than |x| (which may be near zero).
    x = _uniform(128, 133, device, -20.0, 20.0)
    vals = dd_to_mp(mathfn.log(mathfn.exp(x)))
    for v, r in zip(vals, dd_to_mp(x)):
        assert abs(float(v - r)) <= 2.0**-100 * max(1.0, abs(float(r)))


# ---------------------------------------------------------------- trig


def test_sin_cos_accuracy(device):
    # The natural contract for sin/cos is an absolute one: near the zeros
    # of the functions the relative error necessarily degrades.
    x = _uniform(256, 134, device, -30.0, 30.0)
    vals_s = dd_to_mp(mathfn.sin(x))
    vals_c = dd_to_mp(mathfn.cos(x))
    for v, vs, vc in zip(dd_to_mp(x), vals_s, vals_c):
        assert abs(float(vs - mpmath.sin(v))) <= 2.0**-100
        assert abs(float(vc - mpmath.cos(v))) <= 2.0**-100


def test_sin_cos_large_args(device):
    # Reduction loses |x| * 2**-106 absolute accuracy; bound accordingly.
    x = _uniform(128, 135, device, -1e6, 1e6)
    vals_s = dd_to_mp(mathfn.sin(x))
    vals_c = dd_to_mp(mathfn.cos(x))
    for v, vs, vc in zip(dd_to_mp(x), vals_s, vals_c):
        bound = float(abs(v)) * 2.0**-102 + 2.0**-102
        assert abs(float(vs - mpmath.sin(v))) <= bound
        assert abs(float(vc - mpmath.cos(v))) <= bound


def test_trig_identity(device):
    x = _uniform(256, 136, device, -50.0, 50.0)
    s = mathfn.sin(x)
    c = mathfn.cos(x)
    one = core.add(core.mul(s, s), core.mul(c, c))
    # Each of sin/cos carries ~2**-102 relative error, doubled by squaring.
    assert ((one.hi - 1.0).abs() <= 2.0**-100).all()


def test_trig_edges(device):
    x = core.from_tensor(torch.zeros(2, dtype=torch.float64, device=device))
    assert (mathfn.sin(x).hi == 0).all() and (mathfn.sin(x).lo == 0).all()
    assert (mathfn.cos(x).hi == 1).all() and (mathfn.cos(x).lo == 0).all()
    assert (mathfn.tan(x).hi == 0).all()


def test_sin_cos_reduction_boundaries(device):
    # 境界値: _sincos reduces x by 2*pi (q), then by pi/2 into the octant
    # index j in {-2..2}, then by pi/16 into k2 in {-4..4}. Straddle each
    # j-boundary (odd multiples of pi/4 fall between two octants) and each
    # k2 table boundary (odd multiples of pi/32) with a small offset so the
    # rounding lands on either side of the cutoff. Absolute error contract.
    pi = mpmath.pi
    marks = []
    # Around every multiple of pi/2 for j in {-2,-1,0,1,2} plus the wrap at
    # +-2*pi (q boundary) -- probe both sides so both branches execute.
    for k in range(-4, 5):
        c = float(k) * float(pi) / 2.0
        marks += [c - 1e-3, c + 1e-3]
    # Around every k2 table index boundary (k*pi/16) for k in -4..4.
    for k in range(-4, 5):
        c = float(k) * float(pi) / 16.0
        marks += [c - 1e-4, c + 1e-4]
    x = core.from_tensor(torch.tensor(marks, dtype=torch.float64, device=device))
    xm = dd_to_mp(x)
    vals_s = dd_to_mp(mathfn.sin(x))
    vals_c = dd_to_mp(mathfn.cos(x))
    for v, vs, vc in zip(xm, vals_s, vals_c):
        assert abs(float(vs - mpmath.sin(v))) <= 2.0**-100
        assert abs(float(vc - mpmath.cos(v))) <= 2.0**-100


def test_sin_cos_special_values(device):
    # 異常系: reduction of a non-finite argument is undefined; sin/cos of
    # +-inf or nan must be nan (never a spurious finite value).
    x = core.from_tensor(
        torch.tensor(
            [torch.inf, -torch.inf, torch.nan], dtype=torch.float64, device=device
        )
    )
    for r in (mathfn.sin(x), mathfn.cos(x), mathfn.tan(x)):
        assert torch.isnan(r.hi).all()


def test_tan_accuracy(device):
    # Near +-pi/2 the small cos amplifies its absolute error into tan's
    # relative error (cos(1.5) ~ 0.07 -> ~2**-98).
    x = _uniform(256, 137, device, -1.5, 1.5)
    refs = [mpmath.tan(v) for v in dd_to_mp(x)]
    assert_close_mp(mathfn.tan(x), refs, 2.0**-96)


# ---------------------------------------------------------------- hyperbolic


def test_sinh_cosh_tanh_accuracy(device):
    x = _uniform(256, 138, device, -30.0, 30.0)
    for fn, ref_fn, tol in [
        (mathfn.sinh, mpmath.sinh, 2.0**-99),
        (mathfn.cosh, mpmath.cosh, 2.0**-99),
        (mathfn.tanh, mpmath.tanh, 2.0**-99),
    ]:
        refs = [ref_fn(v) for v in dd_to_mp(x)]
        assert_close_mp(fn(x), refs, tol)


def test_sinh_small_and_branch_boundary(device):
    vals = [1e-25, -3e-8, 0.049999, 0.050001, -0.05, 0.02]
    x = core.from_tensor(torch.tensor(vals, dtype=torch.float64, device=device))
    refs = [mpmath.sinh(mpmath.mpf(v)) for v in vals]
    assert_close_mp(mathfn.sinh(x), refs, TOL)
    refs_t = [mpmath.tanh(mpmath.mpf(v)) for v in vals]
    assert_close_mp(mathfn.tanh(x), refs_t, TOL)


def test_tanh_saturation_boundary(device):
    # 境界値: tanh saturates to +-1 (lo forced to 0) for |x| >= 40.0.
    # 1 - tanh(40) ~ 2**-115 is already below DD resolution, so just below
    # the cutoff the true value rounds to 1 in the hi word too, but the lo
    # word is only guaranteed exactly zero once the saturation branch fires.
    vals = [-40.001, -40.0, -39.999, 39.999, 40.0, 40.001]
    x = core.from_tensor(torch.tensor(vals, dtype=torch.float64, device=device))
    r = mathfn.tanh(x)
    # At/above the cutoff: exactly +-1 with a zero lo word.
    for i, v in enumerate(vals):
        if abs(v) >= 40.0:
            assert r.hi[i] == (1.0 if v > 0 else -1.0)
            assert r.lo[i] == 0.0
    # Full-precision reference just below the cutoff (true tanh, not 1).
    refs = [mpmath.tanh(mpmath.mpf(v)) for v in vals]
    assert_close_mp(r, refs, 2.0**-99)


def test_sinh_cosh_overflow_boundary(device):
    # 境界値: sinh/cosh saturate to +-inf for |x| > _EXP_OVERFLOW = 709.79.
    # Just below, the result is a huge-but-finite DD; just above it is inf
    # with a zero lo word.
    vals = [709.0, 709.79, 710.0, -709.0, -710.0]
    x = core.from_tensor(torch.tensor(vals, dtype=torch.float64, device=device))
    s = mathfn.sinh(x)
    c = mathfn.cosh(x)
    # 709.0 is below the cutoff: both must stay finite and accurate.
    refs_s = [mpmath.sinh(mpmath.mpf(v)) for v in vals]
    refs_c = [mpmath.cosh(mpmath.mpf(v)) for v in vals]
    assert (
        torch.isfinite(s.hi[0])
        and abs((dd_to_mp(s)[0] - refs_s[0]) / refs_s[0]) <= 2.0**-95
    )
    assert (
        torch.isfinite(c.hi[0])
        and abs((dd_to_mp(c)[0] - refs_c[0]) / refs_c[0]) <= 2.0**-95
    )
    # 710.0 is above the cutoff: signed inf for sinh, +inf for cosh, lo = 0.
    assert torch.isinf(s.hi[2]) and s.hi[2] > 0 and s.lo[2] == 0.0
    assert torch.isinf(s.hi[4]) and s.hi[4] < 0 and s.lo[4] == 0.0
    assert torch.isinf(c.hi[2]) and c.hi[2] > 0 and c.lo[2] == 0.0
    assert torch.isinf(c.hi[4]) and c.hi[4] > 0 and c.lo[4] == 0.0


def test_hyperbolic_special_values(device):
    # 異常系: sinh/tanh are odd, cosh is even at infinity.
    # sinh(+-inf) = +-inf, cosh(+-inf) = +inf, tanh(+-inf) = +-1, all nan
    # for a nan argument.
    x = core.from_tensor(
        torch.tensor(
            [torch.inf, -torch.inf, torch.nan], dtype=torch.float64, device=device
        )
    )
    s, c, t = mathfn.sinh(x), mathfn.cosh(x), mathfn.tanh(x)
    assert torch.isinf(s.hi[0]) and s.hi[0] > 0
    assert torch.isinf(s.hi[1]) and s.hi[1] < 0
    assert torch.isnan(s.hi[2])
    assert torch.isinf(c.hi[0]) and c.hi[0] > 0
    assert torch.isinf(c.hi[1]) and c.hi[1] > 0
    assert torch.isnan(c.hi[2])
    # tanh saturates on |x| >= 40, and +-inf is well past that, so tanh of
    # +-inf must be exactly +-1; a nan argument stays nan.
    assert t.hi[0] == 1.0 and t.hi[1] == -1.0
    assert torch.isnan(t.hi[2])


def test_sinh_tanh_small_boundary_both_sides(device):
    # 境界値: sinh/tanh switch to the Taylor series for |x| <= _SINH_SMALL
    # = 0.05 and to the exp-pair formula above it. Straddle the cutoff on
    # both signs; the two branches must agree with the reference to full DD
    # accuracy (continuity across the branch is the property under test).
    vals = [-0.05, -0.0500001, -0.0499999, 0.0499999, 0.0500001, 0.05]
    x = core.from_tensor(torch.tensor(vals, dtype=torch.float64, device=device))
    refs_s = [mpmath.sinh(mpmath.mpf(v)) for v in vals]
    refs_t = [mpmath.tanh(mpmath.mpf(v)) for v in vals]
    assert_close_mp(mathfn.sinh(x), refs_s, TOL)
    assert_close_mp(mathfn.tanh(x), refs_t, TOL)


def test_hyperbolic_edges(device):
    x = core.from_tensor(
        torch.tensor(
            [0.0, 50.0, -50.0, 800.0, -800.0], dtype=torch.float64, device=device
        )
    )
    assert (
        mathfn.sinh(x).hi[0] == 0
        and mathfn.cosh(x).hi[0] == 1
        and mathfn.tanh(x).hi[0] == 0
    )
    assert mathfn.tanh(x).hi[1] == 1.0 and mathfn.tanh(x).lo[1] == 0.0
    assert mathfn.tanh(x).hi[2] == -1.0
    assert torch.isinf(mathfn.sinh(x).hi[3]) and mathfn.sinh(x).hi[3] > 0
    assert torch.isinf(mathfn.sinh(x).hi[4]) and mathfn.sinh(x).hi[4] < 0
    assert torch.isinf(mathfn.cosh(x).hi[3]) and mathfn.cosh(x).hi[3] > 0


# ---------------------------------------------------------------- rsqrt / pow


def test_rsqrt_accuracy(device):
    x = _rand(256, 139, device, -300, 300)
    x = core.abs(x)
    refs = [1 / mpmath.sqrt(v) for v in dd_to_mp(x)]
    assert_close_mp(mathfn.rsqrt(x), refs, TOL)


def test_rsqrt_edges(device):
    x = core.from_tensor(
        torch.tensor([1.0, 0.0, -4.0], dtype=torch.float64, device=device)
    )
    r = mathfn.rsqrt(x)
    assert r.hi[0] == 1.0 and r.lo[0] == 0.0
    assert torch.isinf(r.hi[1]) and r.hi[1] > 0
    assert torch.isnan(r.hi[2])


def test_rsqrt_special_values(device):
    # 異常系: rsqrt of any negative value is nan (sqrt domain error), and a
    # nan argument propagates. rsqrt(0) = +inf is the sole finite-input pole
    # (already covered by test_rsqrt_edges).
    x = core.from_tensor(
        torch.tensor([-1.0, -torch.inf, torch.nan], dtype=torch.float64, device=device)
    )
    r = mathfn.rsqrt(x)
    assert torch.isnan(r.hi[0])
    assert torch.isnan(r.hi[1])
    assert torch.isnan(r.hi[2])


def test_rsqrt_positive_infinity(device):
    # 異常系: the mathematically correct value is rsqrt(+inf) = 1/sqrt(inf)
    # = 0.
    #
    # FLAGGED FOR TRIAGE: the Newton residual multiplies x by y**2 with
    # x = inf and y = 1/sqrt(inf) = 0, so core.mul(inf, 0) -> two_prod
    # yields nan and there is no zero/inf guard on the +inf side (only the
    # x == 0 pole is special-cased). This asserts the correct 0; a nan
    # result is an implementation gap, not a test to weaken.
    x = core.from_tensor(torch.tensor([torch.inf], dtype=torch.float64, device=device))
    r = mathfn.rsqrt(x)
    assert r.hi[0] == 0.0


def test_pow_accuracy(device):
    gen = torch.Generator().manual_seed(140)
    base = torch.rand(256, generator=gen, dtype=torch.float64) * 20 + 0.05
    expo = torch.rand(256, generator=gen, dtype=torch.float64) * 10 - 5
    x = core.from_tensor(base.to(device))
    y = core.from_tensor(expo.to(device))
    refs = [
        mpmath.mpf(b) ** mpmath.mpf(e) for b, e in zip(base.tolist(), expo.tolist())
    ]
    assert_close_mp(mathfn.pow(x, y), refs, 2.0**-98)


def test_pow_integer_exponent_negative_base(device):
    # Integer exponents must work for negative bases (backward formulas
    # rely on pow(result, 2)).
    vals = [-2.5, -0.3, 1.7, -4.0]
    x = core.from_tensor(torch.tensor(vals, dtype=torch.float64, device=device))
    xt = DDTensor(x.hi, x.lo)
    for n in (2, 3, -2):
        r = torch.pow(xt, n)
        refs = [mpmath.mpf(v) ** n for v in vals]
        assert_close_mp(core._DD(r.hi, r.lo), refs, 2.0**-100)


def test_pow_exact_case(device):
    x = core.from_tensor(torch.full((2,), 2.0, dtype=torch.float64, device=device))
    y = core.from_tensor(torch.full((2,), 10.0, dtype=torch.float64, device=device))
    assert_close_mp(mathfn.pow(x, y), [mpmath.mpf(1024)] * 2, TOL)


def test_pow_domain_nan(device):
    # 異常系: mathfn.pow(x, y) = exp(y*log(x)) has documented domain x > 0 and
    # returns nan otherwise. A negative base with a non-integer exponent has
    # no real value, so nan is also the mathematically correct answer there;
    # base 0 (log(0) = -inf) and base < 0 both go through the nan path.
    base = core.from_tensor(
        torch.tensor([-2.0, -0.5, 0.0], dtype=torch.float64, device=device)
    )
    expo = core.from_tensor(
        torch.tensor([2.5, 0.3, 3.0], dtype=torch.float64, device=device)
    )
    r = mathfn.pow(base, expo)
    # The exponents on -2.0 and -0.5 are non-integer, so the true value is
    # not real -> nan is correct. pow(0, 3) is mathematically 0, but this
    # float-exponent path documents nan for x <= 0; flag the 0**3 mismatch.
    assert torch.isnan(r.hi[0])
    assert torch.isnan(r.hi[1])
    # NOTE: mathematically pow(0, 3) == 0, but the exp(y*log(x)) path yields
    # a non-finite (nan) result because log(0) = -inf poisons the DD product.
    # Callers needing 0**positive must use the integer path (torch.pow with
    # an int exponent -> pow_int). Assert only that it is not a wrong finite
    # value here.
    assert not torch.isfinite(r.hi[2]) or r.hi[2] == 0.0


def test_pow_zero_and_one_base_integer(device):
    # 異常系 / 境界値 of the integer-exponent path (pow_int, reached via
    # torch.pow with an int exponent): 0**0 == 1 (convention), 0**n == 0 for
    # n > 0, 1**anything == 1, and any base ** 0 == 1 exactly.
    bases = [0.0, 0.0, 0.0, 1.0, -3.0, 7.5]
    x = DDTensor(
        *core.from_tensor(torch.tensor(bases, dtype=torch.float64, device=device))
    )
    # base ** 0 == 1 for every base, including 0 (0**0 convention) and neg.
    r0 = torch.pow(x, 0)
    assert (r0.hi == 1.0).all() and (r0.lo == 0.0).all()
    # base ** 1 is the identity.
    r1 = torch.pow(x, 1)
    assert (r1.hi == torch.tensor(bases, dtype=torch.float64, device=device)).all()
    # 0 ** 3 == 0 exactly via the integer path (contrast test_pow_domain_nan).
    r3 = torch.pow(x, 3)
    assert r3.hi[0] == 0.0 and r3.lo[0] == 0.0
    # 1 ** n == 1.
    assert r3.hi[3] == 1.0 and r3.lo[3] == 0.0


def test_pow_int_large_exponent(device):
    # 正常系: binary exponentiation over a wide range of integer exponents,
    # including a large one that exercises many squarings, on both signs of
    # the base.
    bases = [1.5, -1.5, 0.5, -0.5, 2.0, -2.0]
    x = DDTensor(
        *core.from_tensor(torch.tensor(bases, dtype=torch.float64, device=device))
    )
    for n in (1, 7, 16, 31, -1, -8):
        r = torch.pow(x, n)
        refs = [mpmath.mpf(b) ** n for b in bases]
        # Error grows ~O(log2|n|) DD multiplications; 31 needs ~9 muls, so
        # allow a few extra bits over the single-op MUL_TOL.
        assert_close_mp(core._DD(r.hi, r.lo), refs, 2.0**-96)


def test_pow_fractional_boundaries(device):
    # 正常系 / 境界値: mathfn.pow through exp(y*log(x)) for small/large results
    # and near the argument-reduction cutoffs of the underlying exp
    # (|y*log(x)| straddling multiples of ln2). Bases > 0 keep the domain
    # valid; the largest |y*log(x)| here is ~30, well within exp range.
    base_vals = [0.05, 0.5, 1.0, 2.0, 20.0]
    expo_vals = [2.5, -3.3, 43.0, 0.5, -7.0]
    x = core.from_tensor(torch.tensor(base_vals, dtype=torch.float64, device=device))
    y = core.from_tensor(torch.tensor(expo_vals, dtype=torch.float64, device=device))
    refs = [mpmath.mpf(b) ** mpmath.mpf(e) for b, e in zip(base_vals, expo_vals)]
    # pow inherits exp's ~2**-98 profile plus log's; keep the documented bound.
    assert_close_mp(mathfn.pow(x, y), refs, 2.0**-97)


# ---------------------------------------------------------------- erf / erfc

# erf/erfc share the proven DD profile of the QD-style piecewise algorithm:
# ~2**-99 relative for erf, ~2**-96 for erfc (matching test_nn_functional,
# whose bounds come from the same implementation). erfc degrades slightly
# more because 2 - erfc(|x|) cancels for x < 0 near the origin.
ERF_TOL = 2.0**-99
ERFC_TOL = 2.0**-96


def test_erf_erfc_accuracy(device):
    # 正常系: spread over all three bands (|x| < 1, [1, 2.5], > 2.5) and
    # both signs; erfc is exercised well into the tail where it underflows.
    x = _uniform(256, 144, device, -6.0, 6.0)
    xm = dd_to_mp(x)
    assert_close_mp(mathfn.erf(x), [mpmath.erf(v) for v in xm], ERF_TOL)
    assert_close_mp(mathfn.erfc(x), [mpmath.erfc(v) for v in xm], ERFC_TOL)


def test_erf_erfc_band_boundaries(device):
    # 境界値: erf switches Taylor -> (1 - erfc) at |x| = _ERF_TAYLOR_LIMIT
    # (1.0); _erfc_pos switches Taylor -> Chebyshev at 1.0 and Chebyshev ->
    # continued fraction at _ERF_CHEB_LIMIT (2.5). Straddle both cutoffs on
    # both signs so every band and its mirror execute; the branch selection
    # uses hi <= limit, so probe values immediately on either side.
    eps = 1e-6
    pts = []
    for c in (1.0, 2.5):
        pts += [c - eps, c, c + eps, -(c - eps), -c, -(c + eps)]
    x = core.from_tensor(torch.tensor(pts, dtype=torch.float64, device=device))
    xm = dd_to_mp(x)
    assert_close_mp(mathfn.erf(x), [mpmath.erf(v) for v in xm], ERF_TOL)
    assert_close_mp(mathfn.erfc(x), [mpmath.erfc(v) for v in xm], ERFC_TOL)


def test_erfc_negative_reflection(device):
    # 境界値 / 正常系: for x < 0, erfc(x) = 2 - erfc(|x|). Straddle the sign
    # boundary at 0 (where the reflection turns on) and check a few negative
    # points in each band; near 0 the 2 - erfc cancellation is the weakest
    # spot, so this pins the reflection branch specifically.
    pts = [-1e-12, 1e-12, -0.5, -1.5, -3.0, -0.0]
    x = core.from_tensor(torch.tensor(pts, dtype=torch.float64, device=device))
    xm = dd_to_mp(x)
    assert_close_mp(mathfn.erfc(x), [mpmath.erfc(v) for v in xm], ERFC_TOL)


def test_erf_zero_and_nan(device):
    # 異常系: erf(0) = erfc-complement is exactly 0 (the Taylor series starts
    # at the linear term x, so sign * 0 = 0); a nan argument propagates to
    # nan through both functions. erfc(0) = 1 exactly (1 - erf(0)).
    x = core.from_tensor(
        torch.tensor([0.0, torch.nan], dtype=torch.float64, device=device)
    )
    e = mathfn.erf(x)
    ec = mathfn.erfc(x)
    assert e.hi[0] == 0.0 and e.lo[0] == 0.0
    assert abs(float(dd_to_mp(ec)[0]) - 1.0) <= ERFC_TOL
    assert torch.isnan(e.hi[1]) and torch.isnan(ec.hi[1])


def test_erf_erfc_infinite_limits(device):
    # 異常系: the mathematically correct limits are erf(+inf) = 1,
    # erf(-inf) = -1, erfc(+inf) = 0, erfc(-inf) = 2.
    #
    # FLAGGED FOR TRIAGE: the tail continued fraction forms the denominator
    # via core.mul(b, x) with x = +-inf, and core.mul has no inf/nan guard
    # (unlike core.add), so split(inf) may poison the error term and yield
    # nan instead of the saturated limit. This test asserts the correct
    # mathematical values; if it fails on nan, the fix belongs in the
    # implementation (out of scope here), not in a weakened expectation.
    x = core.from_tensor(
        torch.tensor([torch.inf, -torch.inf], dtype=torch.float64, device=device)
    )
    e = mathfn.erf(x)
    ec = mathfn.erfc(x)
    assert e.hi[0] == 1.0
    assert e.hi[1] == -1.0
    assert ec.hi[0] == 0.0
    assert ec.hi[1] == 2.0


def test_erf_erfc_complementarity(device):
    # 正常系: erf(x) + erfc(x) = 1 must hold to full DD accuracy across all
    # bands (the two functions are computed by different code paths, so this
    # is an independent cross-check beyond the mpmath reference).
    x = _uniform(128, 145, device, -3.0, 3.0)
    s = core.add(mathfn.erf(x), mathfn.erfc(x))
    assert_close_mp(s, [mpmath.mpf(1)] * 128, 2.0**-98)


# ---------------------------------------------------------------- backends


def test_native_kernels_match_python(device):
    # The fused kernels mirror the torch-composition operation order, so
    # they agree to DD accuracy; exact bit-equality is not required where
    # the f64 seed primitives (log/sqrt) differ by 1 ulp between backends.
    from torch_dd import native

    if not native.is_available():
        pytest.skip("native extension is not built")
    x = _uniform(128, 142, device, 0.1, 20.0)
    y = _uniform(128, 143, device, -3.0, 3.0)
    cases = [
        (f, (x,))
        for f in (
            mathfn.exp,
            mathfn.log,
            mathfn.sin,
            mathfn.cos,
            mathfn.tan,
            mathfn.sinh,
            mathfn.cosh,
            mathfn.tanh,
            mathfn.rsqrt,
        )
    ]
    cases.append((mathfn.pow, (x, y)))
    for fn, args in cases:
        native.enable(True)
        a = fn(*args)
        native.enable(False)
        try:
            b = fn(*args)
        finally:
            native.enable(True)
        diff = (a.hi - b.hi).abs() + (a.lo - b.lo).abs()
        bound = 2.0**-98 * torch.clamp(b.hi.abs(), min=1.0)
        assert (diff <= bound).all(), fn


# ---------------------------------------------------------------- DDTensor


def test_ddtensor_dispatch(device):
    x = _uniform(64, 141, device, 0.1, 5.0)
    xt = DDTensor(x.hi, x.lo)
    for torch_fn, dd_fn in [
        (torch.exp, mathfn.exp),
        (torch.log, mathfn.log),
        (torch.sin, mathfn.sin),
        (torch.cos, mathfn.cos),
        (torch.tan, mathfn.tan),
        (torch.sinh, mathfn.sinh),
        (torch.cosh, mathfn.cosh),
        (torch.tanh, mathfn.tanh),
        (torch.rsqrt, mathfn.rsqrt),
    ]:
        r = torch_fn(xt)
        ref = dd_fn(x)
        assert isinstance(r, DDTensor)
        assert (r.hi == ref.hi).all() and (r.lo == ref.lo).all()
    # Integral scalar exponents take the binary-exponentiation path.
    r = torch.pow(xt, 2.0)
    ref = core.mul(x, x)
    assert (r.hi == ref.hi).all() and (r.lo == ref.lo).all()
    # Non-integral exponents use exp(y * log(x)).
    r = torch.pow(xt, 2.5)
    ref = mathfn.pow(
        x, core.from_tensor(torch.full((), 2.5, dtype=torch.float64, device=device))
    )
    assert (r.hi == ref.hi).all() and (r.lo == ref.lo).all()
