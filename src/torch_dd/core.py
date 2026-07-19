"""Core double-double arithmetic (Phase 1: functional API).

A DD value is a normalized pair (hi, lo) of float64 tensors:
    hi = fl(hi + lo),  |lo| <= ulp(hi) / 2
This gives a ~106-bit significand (~32 decimal digits). The exponent range
is that of float64 (unlike IEEE binary128).

Algorithms follow the "accurate" variants of the QD library
(Hida-Li-Bailey 2001). Error bounds are from Joldes-Muller-Popescu,
"Tight and rigorous error bounds for basic building blocks of double-word
arithmetic" (ACM TOMS 2017).

Limitations (as of Phase 1):
    - float64 only.
    - IEEE-compliant propagation of inf/nan is not guaranteed (error terms
      may be contaminated with nan).
    - When error terms fall into the subnormal range (result exponents below
      about -970), the EFTs lose exactness and the accuracy guarantee degrades.
    - No autograd support yet (planned for Phase 2). Do not pass inputs with
      requires_grad set.
"""

from typing import NamedTuple

import torch
from torch import Tensor

from .eft import quick_two_sum, two_prod, two_sum


class DD(NamedTuple):
    """A normalized double-double value (hi + lo)."""

    hi: Tensor
    lo: Tensor


def _require_f64(*tensors: Tensor) -> None:
    for t in tensors:
        if t.dtype != torch.float64:
            raise TypeError(f"expected float64 tensors (got: {t.dtype})")


# ---------------------------------------------------------------- conversions


def from_tensor(t: Tensor) -> DD:
    """Convert a floating-point tensor to DD (exact)."""
    if not t.dtype.is_floating_point:
        raise TypeError(f"expected a floating-point tensor (got: {t.dtype})")
    hi = t.to(torch.float64)
    return DD(hi, torch.zeros_like(hi))


def from_hilo(hi: Tensor, lo: Tensor) -> DD:
    """Normalize an arbitrary float64 pair into a DD representing hi + lo."""
    _require_f64(hi, lo)
    return DD(*two_sum(hi, lo))


def to_tensor(x: DD) -> Tensor:
    """Return the nearest float64 (equal to hi for a normalized DD)."""
    return x.hi


# ---------------------------------------------------------------- arithmetic


def add(x: DD, y: DD) -> DD:
    """Addition (accurate variant). Relative error <= 3 * 2**-106."""
    _require_f64(x.hi, x.lo, y.hi, y.lo)
    s_hi, s_lo = two_sum(x.hi, y.hi)
    t_hi, t_lo = two_sum(x.lo, y.lo)
    s_lo = s_lo + t_hi
    s_hi, s_lo = quick_two_sum(s_hi, s_lo)
    s_lo = s_lo + t_lo
    return DD(*quick_two_sum(s_hi, s_lo))


def add_d(x: DD, d: Tensor) -> DD:
    """DD + float64 tensor."""
    _require_f64(x.hi, x.lo, d)
    s_hi, s_lo = two_sum(x.hi, d)
    s_lo = s_lo + x.lo
    return DD(*quick_two_sum(s_hi, s_lo))


def neg(x: DD) -> DD:
    return DD(-x.hi, -x.lo)


def sub(x: DD, y: DD) -> DD:
    return add(x, neg(y))


def mul(x: DD, y: DD) -> DD:
    """Multiplication. Relative error <= 7 * 2**-106."""
    _require_f64(x.hi, x.lo, y.hi, y.lo)
    p_hi, p_lo = two_prod(x.hi, y.hi)
    p_lo = p_lo + (x.hi * y.lo + x.lo * y.hi)
    return DD(*quick_two_sum(p_hi, p_lo))


def mul_d(x: DD, d: Tensor) -> DD:
    """DD * float64 tensor."""
    _require_f64(x.hi, x.lo, d)
    p_hi, p_lo = two_prod(x.hi, d)
    p_lo = p_lo + x.lo * d
    return DD(*quick_two_sum(p_hi, p_lo))


def div(x: DD, y: DD) -> DD:
    """Division (accurate variant: long division with three refinement steps)."""
    _require_f64(x.hi, x.lo, y.hi, y.lo)
    q1 = x.hi / y.hi
    r = sub(x, mul_d(y, q1))
    q2 = r.hi / y.hi
    r = sub(r, mul_d(y, q2))
    q3 = r.hi / y.hi
    q_hi, q_lo = quick_two_sum(q1, q2)
    return add_d(DD(q_hi, q_lo), q3)


def abs(x: DD) -> DD:  # noqa: A001 - named after torch.abs
    negative = x.hi < 0
    return DD(
        torch.where(negative, -x.hi, x.hi),
        torch.where(negative, -x.lo, x.lo),
    )


# ---------------------------------------------------------------- math


def sqrt(x: DD) -> DD:
    """Square root: one Newton step from a float64 seed (QD algorithm).

    Follows torch semantics for special values: sqrt of a negative value is nan.
    """
    _require_f64(x.hi, x.lo)
    inv = 1.0 / torch.sqrt(x.hi)
    ax = x.hi * inv
    diff = sub(x, DD(*two_prod(ax, ax)))
    corr = diff.hi * (inv * 0.5)
    s_hi, s_lo = two_sum(ax, corr)
    # sqrt(0) must be 0, but the Newton step computes 0 * inf = nan there.
    zero = x.hi == 0
    s_hi = torch.where(zero, torch.zeros_like(s_hi), s_hi)
    s_lo = torch.where(zero, torch.zeros_like(s_lo), s_lo)
    return DD(s_hi, s_lo)


# ---------------------------------------------------------------- reductions


def sum(x: DD, dim: int | None = None, keepdim: bool = False) -> DD:
    """Sum via pairwise (tree) reduction of DD additions.

    The rounding error grows with O(log n) DD additions instead of the O(n)
    float64 roundings of a sequential sum.
    """
    _require_f64(x.hi, x.lo)
    if dim is None:
        total = _tree_sum(DD(x.hi.reshape(-1), x.lo.reshape(-1)), 0)
        return DD(total.hi.reshape(()), total.lo.reshape(()))
    d = dim % x.hi.dim()
    total = _tree_sum(x, d)
    if keepdim:
        return total
    return DD(total.hi.squeeze(d), total.lo.squeeze(d))


def _tree_sum(x: DD, d: int) -> DD:
    """Reduce dimension d to size 1 by repeatedly adding the two halves."""
    n = x.hi.size(d)
    if n == 0:
        shape = list(x.hi.shape)
        shape[d] = 1
        zero = x.hi.new_zeros(shape)
        return DD(zero, torch.zeros_like(zero))
    acc = x
    while n > 1:
        m = (n + 1) // 2
        first = DD(acc.hi.narrow(d, 0, m), acc.lo.narrow(d, 0, m))
        second_hi = acc.hi.narrow(d, m, n - m)
        second_lo = acc.lo.narrow(d, m, n - m)
        if n - m < m:
            pad_shape = list(second_hi.shape)
            pad_shape[d] = m - (n - m)
            pad = second_hi.new_zeros(pad_shape)
            second_hi = torch.cat([second_hi, pad], dim=d)
            second_lo = torch.cat([second_lo, torch.zeros_like(pad)], dim=d)
        acc = add(first, DD(second_hi, second_lo))
        n = m
    return acc


def mm(x: DD, y: DD) -> DD:
    """2-D matrix multiply as broadcasted DD products plus a tree-sum.

    Materializes the full (n, k, m) product tensor: memory-heavy, but keeps
    DD accuracy. Meant to be replaced by fused kernels in a later phase.
    """
    _require_f64(x.hi, x.lo, y.hi, y.lo)
    if x.hi.dim() != 2 or y.hi.dim() != 2:
        raise ValueError("mm expects 2-D operands")
    prod = mul(
        DD(x.hi.unsqueeze(2), x.lo.unsqueeze(2)),
        DD(y.hi.unsqueeze(0), y.lo.unsqueeze(0)),
    )
    return sum(prod, dim=1)


# ---------------------------------------------------------------- comparisons

# For normalized DDs, |lo| <= ulp(hi)/2, so lexicographic comparison
# (hi first) agrees with comparing the values hi + lo.


def eq(x: DD, y: DD) -> Tensor:
    return (x.hi == y.hi) & (x.lo == y.lo)


def ne(x: DD, y: DD) -> Tensor:
    return ~eq(x, y)


def lt(x: DD, y: DD) -> Tensor:
    return (x.hi < y.hi) | ((x.hi == y.hi) & (x.lo < y.lo))


def le(x: DD, y: DD) -> Tensor:
    return (x.hi < y.hi) | ((x.hi == y.hi) & (x.lo <= y.lo))


def gt(x: DD, y: DD) -> Tensor:
    return lt(y, x)


def ge(x: DD, y: DD) -> Tensor:
    return le(y, x)
