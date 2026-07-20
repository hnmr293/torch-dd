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
from .core import DD

_EXP_OVERFLOW = 709.79  # log(DBL_MAX) rounded outward
_EXP_UNDERFLOW = -746.0  # below this even the subnormal range is passed
_TANH_SATURATION = 40.0  # 1 - tanh(40) ~ 2**-115, below DD resolution
_SINH_SMALL = 0.05  # switch to the Taylor series (QD threshold)

_const_cache: dict = {}


def _const(pair, like: Tensor) -> DD:
    key = (id(pair), like.device)
    hit = _const_cache.get(key)
    if hit is None:
        hi = torch.tensor(pair[0], dtype=torch.float64, device=like.device)
        lo = torch.tensor(pair[1], dtype=torch.float64, device=like.device)
        hit = DD(hi, lo)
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


def _where(cond: Tensor, a: DD, b: DD) -> DD:
    return DD(torch.where(cond, a.hi, b.hi), torch.where(cond, a.lo, b.lo))


def _half(x: DD) -> DD:
    return DD(x.hi * 0.5, x.lo * 0.5)


def _double(x: DD) -> DD:
    return DD(x.hi * 2.0, x.lo * 2.0)


# ---------------------------------------------------------------- exp / log


def exp(x: DD) -> DD:
    """exp via exp(x) = 2**m * (exp(r/512))**512 with |r| <= ln2/2.

    The inner Taylor argument is below ln2/1024, so ten terms reach
    ~2**-115; nine squarings unfold the 512 factor.
    """
    core._require_f64(x.hi, x.lo)
    if core._use_native(x.hi):
        return DD(*torch.ops.torch_dd.exp_dd(x.hi.contiguous(), x.lo.contiguous()))
    ln2 = _const(dd_const.LN2, x.hi)
    m = torch.round(x.hi / dd_const.LN2[0])
    m = torch.nan_to_num(m, nan=0.0, posinf=1100.0, neginf=-1100.0)
    m = torch.clamp(m, -1100.0, 1100.0)
    r = core.sub(x, core.mul_d(ln2, m))
    r = DD(r.hi * (1.0 / 512.0), r.lo * (1.0 / 512.0))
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
    return DD(hi, lo)


def log(x: DD) -> DD:
    """log via one Newton step on exp: y1 = y0 + x*exp(-y0) - 1."""
    core._require_f64(x.hi, x.lo)
    if core._use_native(x.hi):
        return DD(*torch.ops.torch_dd.log_dd(x.hi.contiguous(), x.lo.contiguous()))
    y0 = torch.log(x.hi)
    y = DD(y0, torch.zeros_like(y0))
    e = exp(core.neg(y))
    r = core.add(y, core.add_d(core.mul(x, e), -torch.ones_like(x.hi)))
    zero = x.hi == 0
    inf = torch.isinf(x.hi) & (x.hi > 0)
    hi = torch.where(zero, torch.full_like(r.hi, -torch.inf), r.hi)
    hi = torch.where(inf, torch.full_like(hi, torch.inf), hi)
    lo = torch.where(zero | inf, torch.zeros_like(r.lo), r.lo)
    return DD(hi, lo)


# ---------------------------------------------------------------- trig


def _sin_taylor(t: DD) -> DD:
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


def _sincos(x: DD):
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
    u = DD(cos_hi[ka], cos_lo[ka])
    v = DD(sin_hi[ka] * sgn, sin_lo[ka] * sgn)

    s1 = core.add(core.mul(u, st), core.mul(v, ct))
    c1 = core.sub(core.mul(u, ct), core.mul(v, st))

    j1 = j == 1
    jm1 = j == -1
    j2 = j.abs() == 2
    sin_x = _where(j1, c1, _where(jm1, core.neg(c1), _where(j2, core.neg(s1), s1)))
    cos_x = _where(j1, core.neg(s1), _where(jm1, s1, _where(j2, core.neg(c1), c1)))
    return sin_x, cos_x


def sin(x: DD) -> DD:
    core._require_f64(x.hi, x.lo)
    if core._use_native(x.hi):
        return DD(*torch.ops.torch_dd.sin_dd(x.hi.contiguous(), x.lo.contiguous()))
    return _sincos(x)[0]


def cos(x: DD) -> DD:
    core._require_f64(x.hi, x.lo)
    if core._use_native(x.hi):
        return DD(*torch.ops.torch_dd.cos_dd(x.hi.contiguous(), x.lo.contiguous()))
    return _sincos(x)[1]


def tan(x: DD) -> DD:
    core._require_f64(x.hi, x.lo)
    if core._use_native(x.hi):
        return DD(*torch.ops.torch_dd.tan_dd(x.hi.contiguous(), x.lo.contiguous()))
    s, c = _sincos(x)
    return core.div(s, c)


# ---------------------------------------------------------------- hyperbolic


def _sinh_taylor(t: DD) -> DD:
    """sinh for |t| <= 0.05: all-positive odd series, eight terms suffice."""
    t2 = core.mul(t, t)
    p = core.mul(t, t2)
    s = core.add(t, core.mul(p, _const(dd_const.INV_FACT[3], t.hi)))
    for i in range(5, 18, 2):
        p = core.mul(p, t2)
        s = core.add(s, core.mul(p, _const(dd_const.INV_FACT[i], t.hi)))
    return s


def _exp_pair(x: DD):
    e = exp(x)
    one = DD(torch.ones_like(x.hi), torch.zeros_like(x.hi))
    return e, core.div(one, e)


def _saturate(x: DD, r: DD, limit: float) -> DD:
    over = x.hi > limit
    under = x.hi < -limit
    hi = torch.where(over, torch.full_like(r.hi, torch.inf), r.hi)
    hi = torch.where(under, torch.full_like(hi, -torch.inf), hi)
    lo = torch.where(over | under, torch.zeros_like(r.lo), r.lo)
    return DD(hi, lo)


def sinh(x: DD) -> DD:
    core._require_f64(x.hi, x.lo)
    if core._use_native(x.hi):
        return DD(*torch.ops.torch_dd.sinh_dd(x.hi.contiguous(), x.lo.contiguous()))
    e, recip = _exp_pair(x)
    big = _half(core.sub(e, recip))
    r = _where(x.hi.abs() <= _SINH_SMALL, _sinh_taylor(x), big)
    return _saturate(x, r, _EXP_OVERFLOW)


def cosh(x: DD) -> DD:
    core._require_f64(x.hi, x.lo)
    if core._use_native(x.hi):
        return DD(*torch.ops.torch_dd.cosh_dd(x.hi.contiguous(), x.lo.contiguous()))
    e, recip = _exp_pair(x)
    r = _half(core.add(e, recip))
    over = x.hi.abs() > _EXP_OVERFLOW
    hi = torch.where(over, torch.full_like(r.hi, torch.inf), r.hi)
    lo = torch.where(over, torch.zeros_like(r.lo), r.lo)
    return DD(hi, lo)


def tanh(x: DD) -> DD:
    core._require_f64(x.hi, x.lo)
    if core._use_native(x.hi):
        return DD(*torch.ops.torch_dd.tanh_dd(x.hi.contiguous(), x.lo.contiguous()))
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
    return DD(hi, lo)


# ---------------------------------------------------------------- rsqrt / pow


def rsqrt(x: DD) -> DD:
    """1/sqrt(x) via one Newton step: y1 = y0 + y0*(1 - x*y0**2)/2."""
    core._require_f64(x.hi, x.lo)
    if core._use_native(x.hi):
        return DD(*torch.ops.torch_dd.rsqrt_dd(x.hi.contiguous(), x.lo.contiguous()))
    y0 = 1.0 / torch.sqrt(x.hi)
    y = DD(y0, torch.zeros_like(y0))
    resid = core.add_d(core.neg(core.mul(x, core.mul(y, y))), torch.ones_like(x.hi))
    r = core.add(y, core.mul(y, _half(resid)))
    zero = x.hi == 0
    hi = torch.where(zero, torch.full_like(r.hi, torch.inf), r.hi)
    lo = torch.where(zero, torch.zeros_like(r.lo), r.lo)
    return DD(hi, lo)


def pow(x: DD, y: DD) -> DD:  # noqa: A001 - named after torch.pow
    """x**y = exp(y * log(x)); domain x > 0 (nan otherwise, like exp/log).

    For integer exponents use pow_int, which is valid for negative bases.
    """
    core._require_f64(x.hi, x.lo, y.hi, y.lo)
    if core._use_native(x.hi, y.hi):
        return DD(*torch.ops.torch_dd.pow_dd(*core._bc2(x, y)))
    return exp(core.mul(y, log(x)))


def pow_int(x: DD, n: int) -> DD:
    """x**n for integer n by binary exponentiation (valid for any base,
    including negative and zero; n < 0 goes through one DD division).
    Error grows with O(log2 |n|) DD multiplications."""
    core._require_f64(x.hi, x.lo)
    if n == 0:
        return DD(torch.ones_like(x.hi), torch.zeros_like(x.hi))
    m = -n if n < 0 else n
    base = x
    result = None
    while m:
        if m & 1:
            result = base if result is None else core.mul(result, base)
        m >>= 1
        if m:
            base = core.mul(base, base)
    if n < 0:
        one = DD(torch.ones_like(x.hi), torch.zeros_like(x.hi))
        result = core.div(one, result)
    return result
