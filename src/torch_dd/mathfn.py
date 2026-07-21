"""Transcendental functions in DD precision (QD-library algorithms).

All functions are compositions of the core DD operations (which route to
the native kernels), evaluated branch-free with torch.where so they
vectorize on both devices. Constants come from dd_const (exact hex pairs,
mpmath-verified in the tests).

Accuracy notes:
    - exp/log/rsqrt/hyperbolics: a few units of 2**-106 relative.
    - sin/cos/tan: same for moderate arguments; the 2*pi reduction loses
      |x| * 2**-106 absolutely, so accuracy near the zeros of the
      functions degrades proportionally for very large |x|.
    - IEEE inf/nan propagation is best-effort (as library-wide).
"""

import torch
from torch import Tensor

from . import core, dd_const
from .core import _DD

_EXP_OVERFLOW = 709.79  # log(DBL_MAX) rounded outward
_EXP_UNDERFLOW = -746.0  # below this even the subnormal range is passed
_TANH_SATURATION = 40.0  # 1 - tanh(40) ~ 2**-115, below DD resolution
_SINH_SMALL = 0.05  # switch to the Taylor series (QD threshold)

_const_cache: dict = {}


def _const(pair, like: Tensor) -> _DD:
    key = (id(pair), like.device)
    hit = _const_cache.get(key)
    if hit is None:
        hi = torch.tensor(pair[0], dtype=torch.float64, device=like.device)
        lo = torch.tensor(pair[1], dtype=torch.float64, device=like.device)
        hit = _DD(hi, lo)
        _const_cache[key] = hit
    return hit


def _tables(like: Tensor):
    key = ("pi16_tables", like.device)
    hit = _const_cache.get(key)
    if hit is None:
        mk = lambda pairs, i: torch.tensor(  # noqa: E731
            [p[i] for p in pairs], dtype=torch.float64, device=like.device
        )
        hit = (
            mk(dd_const.SIN_PI16, 0),
            mk(dd_const.SIN_PI16, 1),
            mk(dd_const.COS_PI16, 0),
            mk(dd_const.COS_PI16, 1),
        )
        _const_cache[key] = hit
    return hit


def _where(cond: Tensor, a: _DD, b: _DD) -> _DD:
    return _DD(torch.where(cond, a.hi, b.hi), torch.where(cond, a.lo, b.lo))


def _half(x: _DD) -> _DD:
    return _DD(x.hi * 0.5, x.lo * 0.5)


def _double(x: _DD) -> _DD:
    return _DD(x.hi * 2.0, x.lo * 2.0)


# ---------------------------------------------------------------- exp / log


def exp(x: _DD) -> _DD:
    """exp via exp(x) = 2**m * (exp(r/512))**512 with |r| <= ln2/2.

    The inner Taylor argument is below ln2/1024, so ten terms reach
    ~2**-115; nine squarings unfold the 512 factor.
    """
    core._require_f64(x.hi, x.lo)
    if core._use_native(x.hi):
        return _DD(*torch.ops.torch_dd.exp_dd(x.hi.contiguous(), x.lo.contiguous()))
    ln2 = _const(dd_const.LN2, x.hi)
    m = torch.round(x.hi / dd_const.LN2[0])
    m = torch.nan_to_num(m, nan=0.0, posinf=1100.0, neginf=-1100.0)
    m = torch.clamp(m, -1100.0, 1100.0)
    r = core.sub(x, core.mul_d(ln2, m))
    r = _DD(r.hi * (1.0 / 512.0), r.lo * (1.0 / 512.0))
    p = core.mul(r, r)
    s = core.add(r, _half(p))
    for i in range(3, 11):
        p = core.mul(p, r)
        s = core.add(s, core.mul(p, _const(dd_const.INV_FACT[i], x.hi)))
    for _ in range(9):
        s = core.add(core.mul(s, s), _double(s))
    s = core.add_d(s, torch.ones_like(x.hi))
    mi = m.to(torch.int32)
    hi = torch.ldexp(s.hi, mi)
    lo = torch.ldexp(s.lo, mi)
    # Deeply negative arguments can leave the clamped series meaningless
    # (nan); the true result is an exact zero.
    underflow = x.hi < _EXP_UNDERFLOW
    hi = torch.where(underflow, torch.zeros_like(hi), hi)
    lo = torch.where(underflow, torch.zeros_like(lo), lo)
    return _DD(hi, lo)


def log(x: _DD) -> _DD:
    """log via one Newton step on exp: y1 = y0 + x*exp(-y0) - 1."""
    core._require_f64(x.hi, x.lo)
    if core._use_native(x.hi):
        return _DD(*torch.ops.torch_dd.log_dd(x.hi.contiguous(), x.lo.contiguous()))
    y0 = torch.log(x.hi)
    y = _DD(y0, torch.zeros_like(y0))
    e = exp(core.neg(y))
    r = core.add(y, core.add_d(core.mul(x, e), -torch.ones_like(x.hi)))
    zero = x.hi == 0
    inf = torch.isinf(x.hi) & (x.hi > 0)
    hi = torch.where(zero, torch.full_like(r.hi, -torch.inf), r.hi)
    hi = torch.where(inf, torch.full_like(hi, torch.inf), hi)
    lo = torch.where(zero | inf, torch.zeros_like(r.lo), r.lo)
    return _DD(hi, lo)


# ---------------------------------------------------------------- trig


def _sin_taylor(t: _DD) -> _DD:
    """sin for |t| <= pi/32: nine alternating odd terms reach ~2**-120."""
    t2 = core.mul(t, t)
    p = core.mul(t, t2)
    s = core.sub(t, core.mul(p, _const(dd_const.INV_FACT[3], t.hi)))
    negative = False
    for i in range(5, 20, 2):
        p = core.mul(p, t2)
        term = core.mul(p, _const(dd_const.INV_FACT[i], t.hi))
        s = core.sub(s, term) if negative else core.add(s, term)
        negative = not negative
    return s


def _sincos(x: _DD):
    core._require_f64(x.hi, x.lo)
    two_pi = _const(dd_const.TWO_PI, x.hi)
    pi_2 = _const(dd_const.PI_OVER_2, x.hi)
    pi_16 = _const(dd_const.PI_OVER_16, x.hi)
    inv_2pi = _const(dd_const.INV_TWO_PI, x.hi)

    q = torch.round(core.mul(x, inv_2pi).hi)
    z = core.sub(x, core.mul_d(two_pi, q))
    j = torch.round(z.hi / dd_const.PI_OVER_2[0])  # in {-2..2}
    r = core.sub(z, core.mul_d(pi_2, j))
    k2 = torch.round(r.hi / dd_const.PI_OVER_16[0])  # in {-4..4}
    t = core.sub(r, core.mul_d(pi_16, k2))

    st = _sin_taylor(t)
    ct = core.sqrt(core.add_d(core.neg(core.mul(st, st)), torch.ones_like(t.hi)))

    sin_hi, sin_lo, cos_hi, cos_lo = _tables(x.hi)
    ka = torch.nan_to_num(k2, nan=0.0).abs().clamp(max=4.0).to(torch.int64)
    sgn = torch.sign(k2)
    u = _DD(cos_hi[ka], cos_lo[ka])
    v = _DD(sin_hi[ka] * sgn, sin_lo[ka] * sgn)

    s1 = core.add(core.mul(u, st), core.mul(v, ct))
    c1 = core.sub(core.mul(u, ct), core.mul(v, st))

    j1 = j == 1
    jm1 = j == -1
    j2 = j.abs() == 2
    sin_x = _where(j1, c1, _where(jm1, core.neg(c1), _where(j2, core.neg(s1), s1)))
    cos_x = _where(j1, core.neg(s1), _where(jm1, s1, _where(j2, core.neg(c1), c1)))
    return sin_x, cos_x


def sin(x: _DD) -> _DD:
    core._require_f64(x.hi, x.lo)
    if core._use_native(x.hi):
        return _DD(*torch.ops.torch_dd.sin_dd(x.hi.contiguous(), x.lo.contiguous()))
    return _sincos(x)[0]


def cos(x: _DD) -> _DD:
    core._require_f64(x.hi, x.lo)
    if core._use_native(x.hi):
        return _DD(*torch.ops.torch_dd.cos_dd(x.hi.contiguous(), x.lo.contiguous()))
    return _sincos(x)[1]


def tan(x: _DD) -> _DD:
    core._require_f64(x.hi, x.lo)
    if core._use_native(x.hi):
        return _DD(*torch.ops.torch_dd.tan_dd(x.hi.contiguous(), x.lo.contiguous()))
    s, c = _sincos(x)
    return core.div(s, c)


# ---------------------------------------------------------------- hyperbolic


def _sinh_taylor(t: _DD) -> _DD:
    """sinh for |t| <= 0.05: all-positive odd series, eight terms suffice."""
    t2 = core.mul(t, t)
    p = core.mul(t, t2)
    s = core.add(t, core.mul(p, _const(dd_const.INV_FACT[3], t.hi)))
    for i in range(5, 18, 2):
        p = core.mul(p, t2)
        s = core.add(s, core.mul(p, _const(dd_const.INV_FACT[i], t.hi)))
    return s


def _exp_pair(x: _DD):
    e = exp(x)
    one = _DD(torch.ones_like(x.hi), torch.zeros_like(x.hi))
    return e, core.div(one, e)


def _saturate(x: _DD, r: _DD, limit: float) -> _DD:
    over = x.hi > limit
    under = x.hi < -limit
    hi = torch.where(over, torch.full_like(r.hi, torch.inf), r.hi)
    hi = torch.where(under, torch.full_like(hi, -torch.inf), hi)
    lo = torch.where(over | under, torch.zeros_like(r.lo), r.lo)
    return _DD(hi, lo)


def sinh(x: _DD) -> _DD:
    core._require_f64(x.hi, x.lo)
    if core._use_native(x.hi):
        return _DD(*torch.ops.torch_dd.sinh_dd(x.hi.contiguous(), x.lo.contiguous()))
    e, recip = _exp_pair(x)
    big = _half(core.sub(e, recip))
    r = _where(x.hi.abs() <= _SINH_SMALL, _sinh_taylor(x), big)
    return _saturate(x, r, _EXP_OVERFLOW)


def cosh(x: _DD) -> _DD:
    core._require_f64(x.hi, x.lo)
    if core._use_native(x.hi):
        return _DD(*torch.ops.torch_dd.cosh_dd(x.hi.contiguous(), x.lo.contiguous()))
    e, recip = _exp_pair(x)
    r = _half(core.add(e, recip))
    over = x.hi.abs() > _EXP_OVERFLOW
    hi = torch.where(over, torch.full_like(r.hi, torch.inf), r.hi)
    lo = torch.where(over, torch.zeros_like(r.lo), r.lo)
    return _DD(hi, lo)


def tanh(x: _DD) -> _DD:
    core._require_f64(x.hi, x.lo)
    if core._use_native(x.hi):
        return _DD(*torch.ops.torch_dd.tanh_dd(x.hi.contiguous(), x.lo.contiguous()))
    small_mask = x.hi.abs() <= _SINH_SMALL
    s = _sinh_taylor(x)
    c = core.sqrt(core.add_d(core.mul(s, s), torch.ones_like(x.hi)))
    small = core.div(s, c)
    e, recip = _exp_pair(x)
    big = core.div(core.sub(e, recip), core.add(e, recip))
    r = _where(small_mask, small, big)
    sat = x.hi.abs() >= _TANH_SATURATION
    hi = torch.where(sat, torch.sign(x.hi), r.hi)
    lo = torch.where(sat, torch.zeros_like(r.lo), r.lo)
    return _DD(hi, lo)


# ---------------------------------------------------------------- rsqrt / pow


def rsqrt(x: _DD) -> _DD:
    """1/sqrt(x) via one Newton step: y1 = y0 + y0*(1 - x*y0**2)/2."""
    core._require_f64(x.hi, x.lo)
    if core._use_native(x.hi):
        return _DD(*torch.ops.torch_dd.rsqrt_dd(x.hi.contiguous(), x.lo.contiguous()))
    y0 = 1.0 / torch.sqrt(x.hi)
    y = _DD(y0, torch.zeros_like(y0))
    resid = core.add_d(core.neg(core.mul(x, core.mul(y, y))), torch.ones_like(x.hi))
    r = core.add(y, core.mul(y, _half(resid)))
    zero = x.hi == 0
    # 1/sqrt(+inf) = 0; the Newton residual computes x*y0**2 = inf*0 = nan,
    # so the limit must be supplied explicitly (negative x already nans
    # through the sqrt seed).
    posinf = torch.isinf(x.hi) & (x.hi > 0)
    hi = torch.where(zero, torch.full_like(r.hi, torch.inf), r.hi)
    hi = torch.where(posinf, torch.zeros_like(hi), hi)
    lo = torch.where(zero | posinf, torch.zeros_like(r.lo), r.lo)
    return _DD(hi, lo)


def pow(x: _DD, y: _DD) -> _DD:  # noqa: A001 - named after torch.pow
    """x**y = exp(y * log(x)); domain x > 0 (nan otherwise, like exp/log).

    For integer exponents use pow_int, which is valid for negative bases.
    """
    core._require_f64(x.hi, x.lo, y.hi, y.lo)
    if core._use_native(x.hi, y.hi):
        return _DD(*torch.ops.torch_dd.pow_dd(*core._bc2(x, y)))
    return exp(core.mul(y, log(x)))


def _shift_neg_inf_safe(x: _DD, m: _DD) -> _DD:
    """x - m, preserving -inf entries of x: the DD subtraction turns
    -inf - finite into (nan, nan) via -inf - (-inf) inside two_sum, which
    would then dodge exp's underflow guard."""
    s = core.sub(x, m)
    neg = torch.isneginf(x.hi)
    return _DD(
        torch.where(neg, x.hi, s.hi), torch.where(neg, torch.zeros_like(s.lo), s.lo)
    )


def softmax(x: _DD, dim: int) -> _DD:
    """Numerically stable softmax: shift by the row max before exp.
    -inf entries (masking sentinels) contribute exact zeros."""
    m = core.amax(x, dim=dim, keepdim=True)
    e = exp(_shift_neg_inf_safe(x, m))
    return core.div(e, core.sum(e, dim=dim, keepdim=True))


def log_softmax(x: _DD, dim: int) -> _DD:
    m = core.amax(x, dim=dim, keepdim=True)
    xs = _shift_neg_inf_safe(x, m)
    out = core.sub(xs, log(core.sum(exp(xs), dim=dim, keepdim=True)))
    neg = torch.isneginf(x.hi)
    return _DD(
        torch.where(neg, x.hi, out.hi),
        torch.where(neg, torch.zeros_like(out.lo), out.lo),
    )


_ERF_TAYLOR_LIMIT = 1.0
_ERF_CHEB_LIMIT = 2.5
_ERF_TAYLOR_TERMS = 32
_ERFC_CF_TERMS = 120


def _erf_taylor(x: _DD) -> _DD:
    """erf for |x| <= 2.5: (2/sqrt(pi)) * sum (-1)^n x^(2n+1) / (n! (2n+1)).

    At |x| = 2.5 the largest term is ~16, so the alternating sum loses only
    ~4 bits, and 64 terms push the truncation below 2**-110.
    """
    x2 = core.mul(x, x)
    p = x  # x**(2n+1) / n!, maintained incrementally with exact DD steps
    s = x
    negative = True
    for n in range(1, _ERF_TAYLOR_TERMS):
        p = core.div(
            core.mul(p, x2),
            _DD(torch.full_like(x.hi, float(n)), torch.zeros_like(x.hi)),
        )
        term = core.div(
            p, _DD(torch.full_like(x.hi, float(2 * n + 1)), torch.zeros_like(x.hi))
        )
        s = core.sub(s, term) if negative else core.add(s, term)
        negative = not negative
    return core.mul(s, _const(dd_const.TWO_OVER_SQRT_PI, x.hi))


def _erfc_cf(x: _DD) -> _DD:
    """erfc for x >= 2.5 via the Laplace continued fraction, evaluated
    backward with a fixed depth: erfc(x) = exp(-x**2) / (sqrt(pi) x b),
    b = 1 + q1/(1 + q2/(1 + ...)), q_n = n / (2 x**2)."""
    inv_2x2 = core.div(
        _DD(torch.full_like(x.hi, 0.5), torch.zeros_like(x.hi)), core.mul(x, x)
    )
    b = _DD(torch.ones_like(x.hi), torch.zeros_like(x.hi))
    for n in range(_ERFC_CF_TERMS, 0, -1):
        q = core.mul_d(inv_2x2, torch.full_like(x.hi, float(n)))
        b = core.add_d(core.div(q, b), torch.ones_like(x.hi))
    e = exp(core.neg(core.mul(x, x)))
    denom = core.mul(core.mul(b, x), _const(dd_const.SQRT_PI, x.hi))
    return core.div(e, denom)


def _erfcx_cheb(y: _DD) -> _DD:
    """erfcx = erfc * exp(x**2) on [1, 2.5] via Clenshaw over the DD
    Chebyshev coefficients in dd_const (truncation tail ~7e-60)."""
    scale = _DD(torch.full_like(y.hi, 0.75), torch.zeros_like(y.hi))
    t = core.div(core.add_d(y, torch.full_like(y.hi, -1.75)), scale)
    two_t = _DD(t.hi * 2.0, t.lo * 2.0)
    zero = torch.zeros_like(y.hi)
    b1 = _DD(zero, zero)
    b2 = _DD(zero, zero)
    for k in range(len(dd_const.ERFCX_CHEB) - 1, 0, -1):
        c = _const(dd_const.ERFCX_CHEB[k], y.hi)
        b0 = core.add(core.sub(core.mul(two_t, b1), b2), c)
        b2 = b1
        b1 = b0
    c0 = _const(dd_const.ERFCX_CHEB[0], y.hi)
    return core.add(core.sub(core.mul(t, b1), b2), c0)


def _erfc_pos(y: _DD) -> _DD:
    """erfc for y >= 0: 1 - Taylor below 1, Chebyshev erfcx * exp(-y**2)
    on [1, 2.5], continued fraction above (underflowing to an exact 0 for
    very large y through exp)."""
    one = torch.ones_like(y.hi)
    y_small = _DD(torch.clamp(y.hi, max=_ERF_TAYLOR_LIMIT), y.lo)
    small = core.add_d(core.neg(_erf_taylor(y_small)), one)
    y_mid = _DD(torch.clamp(y.hi, _ERF_TAYLOR_LIMIT, _ERF_CHEB_LIMIT), y.lo)
    mid = core.mul(_erfcx_cheb(y_mid), exp(core.neg(core.mul(y_mid, y_mid))))
    y_big = _DD(torch.clamp(y.hi, min=_ERF_CHEB_LIMIT), y.lo)
    big = _erfc_cf(y_big)
    r = _where(
        y.hi <= _ERF_TAYLOR_LIMIT, small, _where(y.hi <= _ERF_CHEB_LIMIT, mid, big)
    )
    return r


def erfc(x: _DD) -> _DD:
    """Complementary error function at full DD relative accuracy."""
    core._require_f64(x.hi, x.lo)
    pos = _erfc_pos(core.abs(x))
    two_minus = core.add_d(core.neg(pos), 2.0 * torch.ones_like(x.hi))
    r = _where(x.hi < 0, two_minus, pos)
    # erfc(+inf) = 0, erfc(-inf) = 2; the tail branch evaluates a continued
    # fraction that produces nan at an infinite argument, so supply the
    # limits explicitly.
    r = _where(
        torch.isposinf(x.hi), _DD(torch.zeros_like(x.hi), torch.zeros_like(x.hi)), r
    )
    r = _where(
        torch.isneginf(x.hi),
        _DD(torch.full_like(x.hi, 2.0), torch.zeros_like(x.hi)),
        r,
    )
    return r


def erf(x: _DD) -> _DD:
    """Error function: Taylor below 1, 1 - erfc above (no cancellation
    there since erfc(1) ~ 0.157)."""
    core._require_f64(x.hi, x.lo)
    ax = core.abs(x)
    small = _erf_taylor(_DD(torch.clamp(ax.hi, max=_ERF_TAYLOR_LIMIT), ax.lo))
    big = core.add_d(
        core.neg(_erfc_pos(_DD(torch.clamp(ax.hi, min=_ERF_TAYLOR_LIMIT), ax.lo))),
        torch.ones_like(x.hi),
    )
    r = _where(ax.hi <= _ERF_TAYLOR_LIMIT, small, big)
    sgn = torch.sign(x.hi)
    out = _DD(r.hi * sgn, r.lo * sgn)
    # erf(+-inf) = +-1; the |x| > 1 branch is 1 - erfc, and erfc's tail
    # continued fraction is nan at an infinite argument, so set the limits.
    inf = torch.isinf(x.hi)
    out = _where(inf, _DD(torch.sign(x.hi), torch.zeros_like(x.hi)), out)
    return out


def pow_int(x: _DD, n: int) -> _DD:
    """x**n for integer n by binary exponentiation (valid for any base,
    including negative and zero; n < 0 goes through one DD division).
    Error grows with O(log2 |n|) DD multiplications."""
    core._require_f64(x.hi, x.lo)
    if n == 0:
        return _DD(torch.ones_like(x.hi), torch.zeros_like(x.hi))
    m = -n if n < 0 else n
    base = x
    # Identity start; multiplying by an exact 1.0 in DD is exact, so this is
    # the plain product for the first set bit.
    result = _DD(torch.ones_like(x.hi), torch.zeros_like(x.hi))
    while m:
        if m & 1:
            result = core.mul(result, base)
        m >>= 1
        if m:
            base = core.mul(base, base)
    if n < 0:
        one = _DD(torch.ones_like(x.hi), torch.zeros_like(x.hi))
        result = core.div(one, result)
    return result
