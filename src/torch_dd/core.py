"""Core double-double arithmetic.

A DD value is a normalized pair (hi, lo) of float64 tensors:
    hi = fl(hi + lo),  |lo| <= ulp(hi) / 2
This gives a ~106-bit significand (~32 decimal digits). The exponent range
is that of float64 (unlike IEEE binary128).

Every operation routes to the native C++/CUDA backend (see native.py) when
it is built and enabled, and otherwise falls back to the pure-torch
reference implementation kept in this module. The two backends produce
bit-identical results for elementwise operations, with two exceptions:
reductions differ in accumulation order, and sqrt may differ by 1 ulp in
lo on CPU because torch.sqrt (the python-path Newton seed) is not
correctly rounded, unlike std::sqrt used by the native kernel.

Algorithms follow the "accurate" variants of the QD library
(Hida-Li-Bailey 2001). Error bounds are from Joldes-Muller-Popescu,
"Tight and rigorous error bounds for basic building blocks of double-word
arithmetic" (ACM TOMS 2017).

Limitations:
    - float64 only.
    - IEEE-compliant propagation of inf/nan is not guaranteed (error terms
      may be contaminated with nan).
    - When error terms fall into the subnormal range (result exponents below
      about -970), the EFTs lose exactness and the accuracy guarantee degrades.
    - No autograd at this functional layer (DDTensor provides it). Do not
      pass inputs with requires_grad set.
"""

import math
from typing import NamedTuple

import torch
from torch import Tensor

from . import native
from .eft import quick_two_sum, two_prod, two_sum


class _DD(NamedTuple):
    """A normalized double-double value (hi + lo)."""

    hi: Tensor
    lo: Tensor


def _require_f64(*tensors: Tensor) -> None:
    for t in tensors:
        if t.dtype != torch.float64:
            raise TypeError(f"expected float64 tensors (got: {t.dtype})")


def _use_native(*tensors: Tensor) -> bool:
    if not native.is_enabled():
        return False
    device = tensors[0].device
    return all(t.device == device for t in tensors)


def _bc2(x: _DD, y: _DD):
    shape = torch.broadcast_shapes(x.hi.shape, y.hi.shape)
    return (
        x.hi.expand(shape).contiguous(),
        x.lo.expand(shape).contiguous(),
        y.hi.expand(shape).contiguous(),
        y.lo.expand(shape).contiguous(),
    )


def _bc_d(x: _DD, d: Tensor):
    shape = torch.broadcast_shapes(x.hi.shape, d.shape)
    return (
        x.hi.expand(shape).contiguous(),
        x.lo.expand(shape).contiguous(),
        d.expand(shape).contiguous(),
    )


# ---------------------------------------------------------------- conversions


def from_tensor(t: Tensor) -> _DD:
    """Convert a floating-point tensor to DD (exact)."""
    if not t.dtype.is_floating_point:
        raise TypeError(f"expected a floating-point tensor (got: {t.dtype})")
    hi = t.to(torch.float64)
    return _DD(hi, torch.zeros_like(hi))


def from_hilo(hi: Tensor, lo: Tensor) -> _DD:
    """Normalize an arbitrary float64 pair into a DD representing hi + lo."""
    _require_f64(hi, lo)
    return _DD(*two_sum(hi, lo))


def to_tensor(x: _DD) -> Tensor:
    """Return the nearest float64 (equal to hi for a normalized DD)."""
    return x.hi


# ---------------------------------------------------------------- arithmetic


def add(x: _DD, y: _DD) -> _DD:
    """Addition (accurate variant). Relative error <= 3 * 2**-106."""
    _require_f64(x.hi, x.lo, y.hi, y.lo)
    if _use_native(x.hi, y.hi):
        return _DD(*torch.ops.torch_dd.add_dd(*_bc2(x, y)))
    s_hi, s_lo = two_sum(x.hi, y.hi)
    t_hi, t_lo = two_sum(x.lo, y.lo)
    s_lo = s_lo + t_hi
    s_hi, s_lo = quick_two_sum(s_hi, s_lo)
    s_lo = s_lo + t_lo
    hi, lo = quick_two_sum(s_hi, s_lo)
    # A non-finite hi sum poisons the error terms (inf - inf = nan inside
    # two_sum, turning even the hi word into nan); fall back to the IEEE
    # double result so inf/nan propagate as they would in float64.
    naive = x.hi + y.hi
    special = ~torch.isfinite(naive)
    return _DD(
        torch.where(special, naive, hi),
        torch.where(special, torch.zeros_like(lo), lo),
    )


def add_d(x: _DD, d: Tensor) -> _DD:
    """DD + float64 tensor."""
    _require_f64(x.hi, x.lo, d)
    if _use_native(x.hi, d):
        return _DD(*torch.ops.torch_dd.add_dd_d(*_bc_d(x, d)))
    s_hi, s_lo = two_sum(x.hi, d)
    s_lo = s_lo + x.lo
    hi, lo = quick_two_sum(s_hi, s_lo)
    naive = x.hi + d
    special = ~torch.isfinite(naive)
    return _DD(
        torch.where(special, naive, hi),
        torch.where(special, torch.zeros_like(lo), lo),
    )


def neg(x: _DD) -> _DD:
    _require_f64(x.hi, x.lo)
    if _use_native(x.hi):
        return _DD(*torch.ops.torch_dd.neg_dd(x.hi.contiguous(), x.lo.contiguous()))
    return _DD(-x.hi, -x.lo)


def sub(x: _DD, y: _DD) -> _DD:
    _require_f64(x.hi, x.lo, y.hi, y.lo)
    if _use_native(x.hi, y.hi):
        return _DD(*torch.ops.torch_dd.sub_dd(*_bc2(x, y)))
    return add(x, neg(y))


def mul(x: _DD, y: _DD) -> _DD:
    """Multiplication. Relative error <= 7 * 2**-106."""
    _require_f64(x.hi, x.lo, y.hi, y.lo)
    if _use_native(x.hi, y.hi):
        return _DD(*torch.ops.torch_dd.mul_dd(*_bc2(x, y)))
    p_hi, p_lo = two_prod(x.hi, y.hi)
    # A non-finite leading product poisons the error term (inf - inf = nan
    # inside two_prod's fma), so fall back to the IEEE double product with a
    # zero error word — mirroring the guard in add/add_d.
    special = ~torch.isfinite(p_hi)
    p_lo = p_lo + (x.hi * y.lo + x.lo * y.hi)
    hi, lo = quick_two_sum(p_hi, p_lo)
    return _DD(
        torch.where(special, p_hi, hi),
        torch.where(special, torch.zeros_like(lo), lo),
    )


def mul_d(x: _DD, d: Tensor) -> _DD:
    """DD * float64 tensor."""
    _require_f64(x.hi, x.lo, d)
    if _use_native(x.hi, d):
        return _DD(*torch.ops.torch_dd.mul_dd_d(*_bc_d(x, d)))
    p_hi, p_lo = two_prod(x.hi, d)
    special = ~torch.isfinite(p_hi)
    p_lo = p_lo + x.lo * d
    hi, lo = quick_two_sum(p_hi, p_lo)
    return _DD(
        torch.where(special, p_hi, hi),
        torch.where(special, torch.zeros_like(lo), lo),
    )


def div(x: _DD, y: _DD) -> _DD:
    """Division. The algorithm is chosen per device, mirroring the native
    kernels bit-for-bit and following measured performance:

    - CUDA: reciprocal + Newton correction (DWDivDW3 scheme, Joldes-Muller-
      Popescu 2017, proven bound 9.8 * 2**-106 for the closely related
      formulation). One float64 divide instead of three serially dependent
      ones — ~2x faster where divides are expensive instruction sequences.
      Both operands are pre-scaled by an exact power of two taken from the
      exponent field of y.hi (built with integer bit operations; Inductor's
      CPU backend miscompiles vectorized frexp/ldexp on torch 2.13), which
      cancels in the quotient but keeps the Newton correction terms out of
      the subnormal range for any magnitude of y. (1.0 - p) - e with an
      exact Dekker two_prod equals the kernel's fma(-ys.hi, t, 1.0)
      bit-for-bit because p is within [0.5, 2] of 1 (Sterbenz).
    - CPU (and other devices): long division with three refinement steps
      (QD accurate variant) — float64 divides are pipelined/vectorized on
      CPU and this measures ~30% faster than the reciprocal scheme there.
    """
    _require_f64(x.hi, x.lo, y.hi, y.lo)
    if _use_native(x.hi, y.hi):
        return _DD(*torch.ops.torch_dd.div_dd(*_bc2(x, y)))
    if x.hi.is_cuda:
        bits = y.hi.contiguous().view(torch.int64)
        exp = torch.clamp(((bits >> 52) & 0x7FF) - 1022, max=1022)
        scale = ((1023 - exp) << 52).view(torch.float64)
        xs = _DD(x.hi * scale, x.lo * scale)
        ys = _DD(y.hi * scale, y.lo * scale)
        t = 1.0 / ys.hi
        p, e = two_prod(ys.hi, t)
        r_hi = (1.0 - p) - e
        r_lo = -(ys.lo * t)
        m = add_d(mul_d(_DD(*two_sum(r_hi, r_lo)), t), t)
        return mul(xs, m)
    q1 = x.hi / y.hi
    r = sub(x, mul_d(y, q1))
    q2 = r.hi / y.hi
    r = sub(r, mul_d(y, q2))
    q3 = r.hi / y.hi
    q_hi, q_lo = quick_two_sum(q1, q2)
    return add_d(_DD(q_hi, q_lo), q3)


def abs(x: _DD) -> _DD:  # noqa: A001 - named after torch.abs
    _require_f64(x.hi, x.lo)
    if _use_native(x.hi):
        return _DD(*torch.ops.torch_dd.abs_dd(x.hi.contiguous(), x.lo.contiguous()))
    negative = x.hi < 0
    return _DD(
        torch.where(negative, -x.hi, x.hi),
        torch.where(negative, -x.lo, x.lo),
    )


# ---------------------------------------------------------------- math


def sqrt(x: _DD) -> _DD:
    """Square root: one Newton step from a float64 seed (QD algorithm).

    Follows torch semantics for special values: sqrt of a negative value is nan.
    """
    _require_f64(x.hi, x.lo)
    if _use_native(x.hi):
        return _DD(*torch.ops.torch_dd.sqrt_dd(x.hi.contiguous(), x.lo.contiguous()))
    inv = 1.0 / torch.sqrt(x.hi)
    ax = x.hi * inv
    diff = sub(x, _DD(*two_prod(ax, ax)))
    corr = diff.hi * (inv * 0.5)
    s_hi, s_lo = two_sum(ax, corr)
    # sqrt(0) must be 0, but the Newton step computes 0 * inf = nan there.
    zero = x.hi == 0
    s_hi = torch.where(zero, torch.zeros_like(s_hi), s_hi)
    s_lo = torch.where(zero, torch.zeros_like(s_lo), s_lo)
    return _DD(s_hi, s_lo)


# ---------------------------------------------------------------- reductions

# Reduce with at most this many elements per native row-reduction call so the
# work parallelizes over rows.
_SUM_CHUNK = 4096


def sum(x: _DD, dim: int | None = None, keepdim: bool = False) -> _DD:
    """Sum in DD precision.

    The pure-torch path uses a pairwise (tree) reduction; the native path
    accumulates sequentially in chunks. Both bound the error far below a
    plain float64 sum, but their accumulation orders differ, so results are
    not bit-identical across backends.
    """
    _require_f64(x.hi, x.lo)
    if _use_native(x.hi, x.lo):
        if dim is None:
            return _native_sum_flat(x.hi, x.lo)
        return _native_sum_dim(x, dim % x.hi.dim(), keepdim)
    if dim is None:
        total = _tree_sum(_DD(x.hi.reshape(-1), x.lo.reshape(-1)), 0)
        return _DD(total.hi.reshape(()), total.lo.reshape(()))
    d = dim % x.hi.dim()
    total = _tree_sum(x, d)
    if keepdim:
        return total
    return _DD(total.hi.squeeze(d), total.lo.squeeze(d))


def _native_sum_flat(hi: Tensor, lo: Tensor) -> _DD:
    hi = hi.reshape(-1).contiguous()
    lo = lo.reshape(-1).contiguous()
    n = hi.numel()
    while n > _SUM_CHUNK:
        rows = (n + _SUM_CHUNK - 1) // _SUM_CHUNK
        pad = rows * _SUM_CHUNK - n
        if pad:
            hi = torch.cat([hi, hi.new_zeros(pad)])
            lo = torch.cat([lo, lo.new_zeros(pad)])
        hi, lo = torch.ops.torch_dd.sum_dd_rows(
            hi.view(rows, _SUM_CHUNK), lo.view(rows, _SUM_CHUNK)
        )
        n = rows
    hi, lo = torch.ops.torch_dd.sum_dd_rows(hi.view(1, n), lo.view(1, n))
    return _DD(hi.reshape(()), lo.reshape(()))


def _native_sum_dim(x: _DD, d: int, keepdim: bool) -> _DD:
    hi = x.hi.movedim(d, -1).contiguous()
    lo = x.lo.movedim(d, -1).contiguous()
    k = hi.shape[-1]
    lead = hi.shape[:-1]
    rows = math.prod(lead)
    s_hi, s_lo = torch.ops.torch_dd.sum_dd_rows(hi.view(rows, k), lo.view(rows, k))
    s_hi = s_hi.view(lead)
    s_lo = s_lo.view(lead)
    if keepdim:
        s_hi = s_hi.unsqueeze(d)
        s_lo = s_lo.unsqueeze(d)
    return _DD(s_hi, s_lo)


def _tree_sum(x: _DD, d: int) -> _DD:
    """Reduce dimension d to size 1 by repeatedly adding the two halves."""
    n = x.hi.size(d)
    if n == 0:
        shape = list(x.hi.shape)
        shape[d] = 1
        zero = x.hi.new_zeros(shape)
        return _DD(zero, torch.zeros_like(zero))
    acc = x
    while n > 1:
        m = (n + 1) // 2
        first = _DD(acc.hi.narrow(d, 0, m), acc.lo.narrow(d, 0, m))
        second_hi = acc.hi.narrow(d, m, n - m)
        second_lo = acc.lo.narrow(d, m, n - m)
        if n - m < m:
            pad_shape = list(second_hi.shape)
            pad_shape[d] = m - (n - m)
            pad = second_hi.new_zeros(pad_shape)
            second_hi = torch.cat([second_hi, pad], dim=d)
            second_lo = torch.cat([second_lo, torch.zeros_like(pad)], dim=d)
        acc = add(first, _DD(second_hi, second_lo))
        n = m
    return acc


def _where_dd(cond: Tensor, a: _DD, b: _DD) -> _DD:
    return _DD(torch.where(cond, a.hi, b.hi), torch.where(cond, a.lo, b.lo))


def _tree_extreme(x: _DD, d: int, largest: bool) -> _DD:
    """Reduce dimension d to size 1 by pairwise max/min (lexicographic)."""
    n = x.hi.size(d)
    pad_value = -torch.inf if largest else torch.inf
    acc = x
    while n > 1:
        m = (n + 1) // 2
        first = _DD(acc.hi.narrow(d, 0, m), acc.lo.narrow(d, 0, m))
        second_hi = acc.hi.narrow(d, m, n - m)
        second_lo = acc.lo.narrow(d, m, n - m)
        if n - m < m:
            pad_shape = list(second_hi.shape)
            pad_shape[d] = m - (n - m)
            pad = second_hi.new_full(pad_shape, pad_value)
            second_hi = torch.cat([second_hi, pad], dim=d)
            second_lo = torch.cat([second_lo, torch.zeros_like(pad)], dim=d)
        second = _DD(second_hi, second_lo)
        take = gt(first, second) if largest else lt(first, second)
        acc = _where_dd(take, first, second)
        n = m
    return acc


def _extreme(x: _DD, dim: int | None, keepdim: bool, largest: bool) -> _DD:
    _require_f64(x.hi, x.lo)
    if dim is None:
        total = _tree_extreme(_DD(x.hi.reshape(-1), x.lo.reshape(-1)), 0, largest)
        return _DD(total.hi.reshape(()), total.lo.reshape(()))
    d = dim % x.hi.dim()
    total = _tree_extreme(x, d, largest)
    if keepdim:
        return total
    return _DD(total.hi.squeeze(d), total.lo.squeeze(d))


def amax(x: _DD, dim: int | None = None, keepdim: bool = False) -> _DD:
    """Maximum in DD precision (lexicographic pairwise reduction)."""
    return _extreme(x, dim, keepdim, largest=True)


def amin(x: _DD, dim: int | None = None, keepdim: bool = False) -> _DD:
    """Minimum in DD precision (lexicographic pairwise reduction)."""
    return _extreme(x, dim, keepdim, largest=False)


def mean(x: _DD, dim: int | None = None, keepdim: bool = False) -> _DD:
    """Mean: DD sum followed by one full-precision DD division."""
    _require_f64(x.hi, x.lo)
    count = x.hi.numel() if dim is None else x.hi.size(dim)
    total = sum(x, dim=dim, keepdim=keepdim)
    denom = from_tensor(
        torch.full((), float(count), dtype=torch.float64, device=x.hi.device)
    )
    return div(total, denom)


def mm(x: _DD, y: _DD) -> _DD:
    """2-D matrix multiply in DD precision.

    The pure-torch path materializes the full (n, k, m) product tensor and
    tree-sums it; the native path accumulates per output element using the
    sloppy DD addition (QD default). CUDA splits long K reductions when the
    output grid is too small to occupy the GPU, then combines the partials
    with accurate DD addition. Both stay within the
    O(k * 2**-105 * sum|a_ik * b_kj|) contract.
    """
    _require_f64(x.hi, x.lo, y.hi, y.lo)
    if x.hi.dim() != 2 or y.hi.dim() != 2:
        raise ValueError("mm expects 2-D operands")
    if x.hi.device == y.hi.device:
        from . import ozaki

        if ozaki.should_use(x, y):
            try:
                return ozaki._mm_checked(x, y)
            except RuntimeError:
                # The INT8 engine can hit a hardware/cuBLAS shape limit that
                # slips past should_use (e.g. torch._int_mm rejecting a row
                # count); fall through to the always-correct FP64 kernel. The
                # cuBLAS status error is recoverable, so the context is intact.
                pass
    if _use_native(x.hi, y.hi):
        return _DD(
            *torch.ops.torch_dd.mm_dd(
                x.hi.contiguous(),
                x.lo.contiguous(),
                y.hi.contiguous(),
                y.lo.contiguous(),
            )
        )
    prod = mul(
        _DD(x.hi.unsqueeze(2), x.lo.unsqueeze(2)),
        _DD(y.hi.unsqueeze(0), y.lo.unsqueeze(0)),
    )
    return sum(prod, dim=1)


# ---------------------------------------------------------------- comparisons

# For normalized DDs, |lo| <= ulp(hi)/2, so lexicographic comparison
# (hi first) agrees with comparing the values hi + lo.

# Keep in sync with CmpMode in csrc/dd_math.h.
_CMP_MODES = {"eq": 0, "ne": 1, "lt": 2, "le": 3, "gt": 4, "ge": 5}


def _cmp_native(x: _DD, y: _DD, mode: str) -> Tensor:
    ah, al, bh, bl = _bc2(x, y)
    return torch.ops.torch_dd.cmp_dd(ah, al, bh, bl, _CMP_MODES[mode])


def eq(x: _DD, y: _DD) -> Tensor:
    if _use_native(x.hi, y.hi):
        return _cmp_native(x, y, "eq")
    return (x.hi == y.hi) & (x.lo == y.lo)


def ne(x: _DD, y: _DD) -> Tensor:
    if _use_native(x.hi, y.hi):
        return _cmp_native(x, y, "ne")
    return ~eq(x, y)


def lt(x: _DD, y: _DD) -> Tensor:
    if _use_native(x.hi, y.hi):
        return _cmp_native(x, y, "lt")
    return (x.hi < y.hi) | ((x.hi == y.hi) & (x.lo < y.lo))


def le(x: _DD, y: _DD) -> Tensor:
    if _use_native(x.hi, y.hi):
        return _cmp_native(x, y, "le")
    return (x.hi < y.hi) | ((x.hi == y.hi) & (x.lo <= y.lo))


def gt(x: _DD, y: _DD) -> Tensor:
    if _use_native(x.hi, y.hi):
        return _cmp_native(x, y, "gt")
    return lt(y, x)


def ge(x: _DD, y: _DD) -> Tensor:
    if _use_native(x.hi, y.hi):
        return _cmp_native(x, y, "ge")
    return le(y, x)
