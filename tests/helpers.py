"""Shared test utilities: mpmath reference arithmetic and random operand generation."""

import torch
from mpmath import mp, mpf

from torch_dd import from_hilo

# 256 bits is far beyond the ~106-bit double-double significand, so a single
# reference operation at this precision is effectively exact for our purposes.
mp.prec = 256

# Tolerances derived from the proven bounds in Joldes-Muller-Popescu
# (ACM TOMS 2017): add <= 3*2^-106, mul <= 7*2^-106, with headroom so the
# tests only fail on real regressions.
ADD_TOL = 2.0**-102
MUL_TOL = 2.0**-101
DIV_TOL = 2.0**-100


def rand_f64(n, gen, emin, emax):
    """Random float64 values: mantissa in +-[0.5, 1.5), exponent in [emin, emax]."""
    mant = torch.rand(n, generator=gen, dtype=torch.float64) + 0.5
    sign = torch.where(
        torch.rand(n, generator=gen) < 0.5, -1.0, 1.0
    ).to(torch.float64)
    exp = torch.randint(emin, emax + 1, (n,), generator=gen)
    return torch.ldexp(mant * sign, exp)


def rand_dd(n, gen, emin, emax, device):
    """Random normalized DD operands with nonzero lo parts."""
    hi = rand_f64(n, gen, emin, emax)
    lo = hi * (torch.rand(n, generator=gen, dtype=torch.float64) - 0.5) * 2.0**-52
    return from_hilo(hi.to(device), lo.to(device))


def dd_to_mp(x):
    """Convert a DD (any device/shape, flattened) to a list of exact mpf values."""
    his = x.hi.reshape(-1).cpu().tolist()
    los = x.lo.reshape(-1).cpu().tolist()
    return [mpf(h) + mpf(l) for h, l in zip(his, los)]


def assert_close_mp(x, refs, tol):
    """Assert each DD element matches its mpf reference within a relative tolerance."""
    vals = dd_to_mp(x)
    assert len(vals) == len(refs)
    for i, (v, r) in enumerate(zip(vals, refs)):
        if r == 0:
            assert v == 0, f"element {i}: expected exact 0, got {v}"
        else:
            err = abs((v - r) / r)
            assert err <= tol, f"element {i}: relative error {float(err)} > {tol}"
