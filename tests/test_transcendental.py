"""Accuracy tests for the transcendental DD functions against mpmath.

The constants module is verified value-by-value first, so a transcription
error in the generated hex pairs cannot survive the suite.
"""

import mpmath
import pytest
import torch

import torch_dd as dd
from torch_dd import dd_const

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
    return dd.from_hilo(u.to(device), tail.to(device))


# ---------------------------------------------------------------- exp / log


def test_exp_accuracy(device):
    x = _uniform(256, 130, device, -30.0, 30.0)
    refs = [mpmath.exp(v) for v in dd_to_mp(x)]
    assert_close_mp(dd.exp(x), refs, TOL)


def test_exp_large_args(device):
    # The reduction constant ln2 carries a 2**-108 representation error
    # that scales with m ~ |x|/ln2, so ~2**-98 is the theoretical floor at
    # |x| ~ 700 (same profile as the QD library). x >= -670 keeps the lo
    # component of the result out of the subnormal range.
    x = _uniform(128, 131, device, -670.0, 709.0)
    refs = [mpmath.exp(v) for v in dd_to_mp(x)]
    assert_close_mp(dd.exp(x), refs, 2.0**-95)


def test_exp_subnormal_lo_degradation(device):
    # exp(-700) ~ 2**-1010: its lo component (~2**-1063) is subnormal, so
    # DD precision degrades to ~64 bits there — the documented DD
    # representation limit, not an algorithm property.
    x = dd.from_tensor(torch.full((1,), -700.0, dtype=torch.float64, device=device))
    ref = mpmath.exp(mpmath.mpf(-700))
    assert_close_mp(dd.exp(x), [ref], 2.0**-60)


def test_exp_edges(device):
    x = dd.from_tensor(
        torch.tensor([0.0, 1000.0, -1000.0], dtype=torch.float64, device=device)
    )
    r = dd.exp(x)
    assert r.hi[0] == 1.0 and r.lo[0] == 0.0
    assert torch.isinf(r.hi[1]) and r.hi[1] > 0
    assert r.hi[2] == 0.0


def test_log_accuracy(device):
    x = _rand(256, 132, device, -300, 300)
    x = dd.abs(x)
    refs = [mpmath.log(v) for v in dd_to_mp(x)]
    assert_close_mp(dd.log(x), refs, TOL)


def test_log_near_one(device):
    # The Newton-on-exp log has an ~2**-133 absolute error floor here, but
    # the result itself is ~2**-40, so the achievable relative error is
    # ~2**-93 (log1p would be needed for better; same behavior as QD).
    one = torch.ones(4, dtype=torch.float64, device=device)
    x = dd.from_hilo(one, torch.full_like(one, 2.0**-40))
    ref = mpmath.log(1 + mpmath.mpf(2) ** -40)
    assert_close_mp(dd.log(x), [ref] * 4, 2.0**-90)


def test_log_edges(device):
    x = dd.from_tensor(
        torch.tensor([1.0, 0.0, -1.0], dtype=torch.float64, device=device)
    )
    r = dd.log(x)
    assert r.hi[0] == 0.0 and r.lo[0] == 0.0
    assert torch.isinf(r.hi[1]) and r.hi[1] < 0
    assert torch.isnan(r.hi[2])


def test_exp_log_roundtrip(device):
    # exp's relative error becomes an absolute error of log, so compare
    # against max(1, |x|) rather than |x| (which may be near zero).
    x = _uniform(128, 133, device, -20.0, 20.0)
    vals = dd_to_mp(dd.log(dd.exp(x)))
    for v, r in zip(vals, dd_to_mp(x)):
        assert abs(float(v - r)) <= 2.0**-100 * max(1.0, abs(float(r)))


# ---------------------------------------------------------------- trig


def test_sin_cos_accuracy(device):
    # The natural contract for sin/cos is an absolute one: near the zeros
    # of the functions the relative error necessarily degrades.
    x = _uniform(256, 134, device, -30.0, 30.0)
    vals_s = dd_to_mp(dd.sin(x))
    vals_c = dd_to_mp(dd.cos(x))
    for v, vs, vc in zip(dd_to_mp(x), vals_s, vals_c):
        assert abs(float(vs - mpmath.sin(v))) <= 2.0**-100
        assert abs(float(vc - mpmath.cos(v))) <= 2.0**-100


def test_sin_cos_large_args(device):
    # Reduction loses |x| * 2**-106 absolute accuracy; bound accordingly.
    x = _uniform(128, 135, device, -1e6, 1e6)
    vals_s = dd_to_mp(dd.sin(x))
    vals_c = dd_to_mp(dd.cos(x))
    for v, vs, vc in zip(dd_to_mp(x), vals_s, vals_c):
        bound = float(abs(v)) * 2.0**-102 + 2.0**-102
        assert abs(float(vs - mpmath.sin(v))) <= bound
        assert abs(float(vc - mpmath.cos(v))) <= bound


def test_trig_identity(device):
    x = _uniform(256, 136, device, -50.0, 50.0)
    s = dd.sin(x)
    c = dd.cos(x)
    one = dd.add(dd.mul(s, s), dd.mul(c, c))
    # Each of sin/cos carries ~2**-102 relative error, doubled by squaring.
    assert ((one.hi - 1.0).abs() <= 2.0**-100).all()


def test_trig_edges(device):
    x = dd.from_tensor(torch.zeros(2, dtype=torch.float64, device=device))
    assert (dd.sin(x).hi == 0).all() and (dd.sin(x).lo == 0).all()
    assert (dd.cos(x).hi == 1).all() and (dd.cos(x).lo == 0).all()
    assert (dd.tan(x).hi == 0).all()


def test_tan_accuracy(device):
    # Near +-pi/2 the small cos amplifies its absolute error into tan's
    # relative error (cos(1.5) ~ 0.07 -> ~2**-98).
    x = _uniform(256, 137, device, -1.5, 1.5)
    refs = [mpmath.tan(v) for v in dd_to_mp(x)]
    assert_close_mp(dd.tan(x), refs, 2.0**-96)


# ---------------------------------------------------------------- hyperbolic


def test_sinh_cosh_tanh_accuracy(device):
    x = _uniform(256, 138, device, -30.0, 30.0)
    for fn, ref_fn, tol in [
        (dd.sinh, mpmath.sinh, 2.0**-99),
        (dd.cosh, mpmath.cosh, 2.0**-99),
        (dd.tanh, mpmath.tanh, 2.0**-99),
    ]:
        refs = [ref_fn(v) for v in dd_to_mp(x)]
        assert_close_mp(fn(x), refs, tol)


def test_sinh_small_and_branch_boundary(device):
    vals = [1e-25, -3e-8, 0.049999, 0.050001, -0.05, 0.02]
    x = dd.from_tensor(torch.tensor(vals, dtype=torch.float64, device=device))
    refs = [mpmath.sinh(mpmath.mpf(v)) for v in vals]
    assert_close_mp(dd.sinh(x), refs, TOL)
    refs_t = [mpmath.tanh(mpmath.mpf(v)) for v in vals]
    assert_close_mp(dd.tanh(x), refs_t, TOL)


def test_hyperbolic_edges(device):
    x = dd.from_tensor(
        torch.tensor([0.0, 50.0, -50.0, 800.0, -800.0], dtype=torch.float64, device=device)
    )
    assert dd.sinh(x).hi[0] == 0 and dd.cosh(x).hi[0] == 1 and dd.tanh(x).hi[0] == 0
    assert dd.tanh(x).hi[1] == 1.0 and dd.tanh(x).lo[1] == 0.0
    assert dd.tanh(x).hi[2] == -1.0
    assert torch.isinf(dd.sinh(x).hi[3]) and dd.sinh(x).hi[3] > 0
    assert torch.isinf(dd.sinh(x).hi[4]) and dd.sinh(x).hi[4] < 0
    assert torch.isinf(dd.cosh(x).hi[3]) and dd.cosh(x).hi[3] > 0


# ---------------------------------------------------------------- rsqrt / pow


def test_rsqrt_accuracy(device):
    x = _rand(256, 139, device, -300, 300)
    x = dd.abs(x)
    refs = [1 / mpmath.sqrt(v) for v in dd_to_mp(x)]
    assert_close_mp(dd.rsqrt(x), refs, TOL)


def test_rsqrt_edges(device):
    x = dd.from_tensor(
        torch.tensor([1.0, 0.0, -4.0], dtype=torch.float64, device=device)
    )
    r = dd.rsqrt(x)
    assert r.hi[0] == 1.0 and r.lo[0] == 0.0
    assert torch.isinf(r.hi[1]) and r.hi[1] > 0
    assert torch.isnan(r.hi[2])


def test_pow_accuracy(device):
    gen = torch.Generator().manual_seed(140)
    base = torch.rand(256, generator=gen, dtype=torch.float64) * 20 + 0.05
    expo = torch.rand(256, generator=gen, dtype=torch.float64) * 10 - 5
    x = dd.from_tensor(base.to(device))
    y = dd.from_tensor(expo.to(device))
    refs = [mpmath.mpf(b) ** mpmath.mpf(e) for b, e in zip(base.tolist(), expo.tolist())]
    assert_close_mp(dd.pow(x, y), refs, 2.0**-98)


def test_pow_integer_exponent_negative_base(device):
    # Integer exponents must work for negative bases (backward formulas
    # rely on pow(result, 2)).
    vals = [-2.5, -0.3, 1.7, -4.0]
    x = dd.from_tensor(torch.tensor(vals, dtype=torch.float64, device=device))
    xt = dd.DDTensor(x.hi, x.lo)
    for n in (2, 3, -2):
        r = torch.pow(xt, n)
        refs = [mpmath.mpf(v) ** n for v in vals]
        assert_close_mp(dd.DD(r.hi, r.lo), refs, 2.0**-100)


def test_pow_exact_case(device):
    x = dd.from_tensor(torch.full((2,), 2.0, dtype=torch.float64, device=device))
    y = dd.from_tensor(torch.full((2,), 10.0, dtype=torch.float64, device=device))
    assert_close_mp(dd.pow(x, y), [mpmath.mpf(1024)] * 2, TOL)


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
    cases = [(f, (x,)) for f in (dd.exp, dd.log, dd.sin, dd.cos, dd.tan,
                                 dd.sinh, dd.cosh, dd.tanh, dd.rsqrt)]
    cases.append((dd.pow, (x, y)))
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
    xt = dd.DDTensor(x.hi, x.lo)
    for torch_fn, dd_fn in [
        (torch.exp, dd.exp),
        (torch.log, dd.log),
        (torch.sin, dd.sin),
        (torch.cos, dd.cos),
        (torch.tan, dd.tan),
        (torch.sinh, dd.sinh),
        (torch.cosh, dd.cosh),
        (torch.tanh, dd.tanh),
        (torch.rsqrt, dd.rsqrt),
    ]:
        r = torch_fn(xt)
        ref = dd_fn(x)
        assert isinstance(r, dd.DDTensor)
        assert (r.hi == ref.hi).all() and (r.lo == ref.lo).all()
    # Integral scalar exponents take the binary-exponentiation path.
    r = torch.pow(xt, 2.0)
    ref = dd.mul(x, x)
    assert (r.hi == ref.hi).all() and (r.lo == ref.lo).all()
    # Non-integral exponents use exp(y * log(x)).
    r = torch.pow(xt, 2.5)
    ref = dd.pow(x, dd.from_tensor(torch.full((), 2.5, dtype=torch.float64, device=device)))
    assert (r.hi == ref.hi).all() and (r.lo == ref.lo).all()
