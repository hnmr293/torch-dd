"""Ozaki-scheme DD matrix multiplication on INT8 tensor cores (CUDA).

The scheme (Ozaki-Ogita-Oishi-Rump 2012) turns one high-precision matrix
product into a sum of error-free low-precision products:

1.  Each DD entry is normalized by a shared power-of-two exponent per row
    of A / column of B (so the scaling cancels per output element) and
    split into ``_NUM_SLICES`` signed 6-bit digits. All splitting steps are
    exact DD operations.
2.  Digit-pair products are computed with ``torch._int_mm`` (int8 inputs,
    int32 accumulation). With 6-bit digits the int32 dot products are
    exact for k up to 2**19.
3.  The pairwise products are grouped by digit-level q = s + t (equal
    power-of-two weight), summed exactly in float64, and accumulated into
    a DD result from the smallest level upward. Only these final DD
    additions round, so the total error stays far inside the
    O(k * 2**-105 * sum|a_ik * b_kj|) contract of dd.mm.

Compared to the FP64 kernel this path uses the INT8 tensor cores instead
of the FP64 pipe, which profiling showed to be the mm bottleneck on
consumer GPUs (FP64 at 1:64).

Memory note: the level buffer holds (2 * _NUM_SLICES - 1) float64 copies
of the output matrix (~280 bytes per output element).
"""

import torch
from torch import Tensor

from . import native

_SLICE_BITS = 6
# 6 * 18 = 108 bits covers the 107-bit DD significand.
_NUM_SLICES = 18
_LEVELS = 2 * _NUM_SLICES - 1
# torch._int_mm requires n, m > 16 and k a positive multiple of 8.
_MIN_DIM = 32
# int32 dot-product exactness: k * 64 * 64 < 2**31.
_MAX_K = (1 << 31) >> (2 * _SLICE_BITS)
# Work threshold (n*k*m) above which this path beats the FP64 kernel;
# measured on RTX 4070 (see benchmarks/).
_MIN_WORK = 1 << 24

_enabled = True


def is_available() -> bool:
    return hasattr(torch, "_int_mm")


def enable(flag: bool) -> None:
    """Turn the Ozaki mm path on/off (dd.mm then uses the FP64 kernel)."""
    global _enabled
    _enabled = flag


def is_enabled() -> bool:
    return _enabled and is_available()


def should_use(x, y) -> bool:
    """Routing decision for core.mm. Includes host syncs (finiteness and
    the dynamic-range contract check)."""
    if not (is_enabled() and x.hi.is_cuda):
        return False
    n, k = x.hi.shape
    m = y.hi.shape[1]
    if k > _MAX_K or n * k * m < _MIN_WORK:
        return False
    finite = (
        torch.isfinite(x.hi).all()
        & torch.isfinite(x.lo).all()
        & torch.isfinite(y.hi).all()
        & torch.isfinite(y.lo).all()
    )
    return bool(finite.item()) and _contract_ok(x, y)


def _contract_ok(x, y) -> bool:
    """Check that slice truncation stays within the dd.mm accuracy contract.

    The digits drop at most 2**(E_i - 107) per A entry (2**(F_j - 107) for
    B, including the extraction rounding), so per output element the
    truncation error is bounded by
        2**-107 * (2**E_i * sum_k|b_kj| + 2**F_j * sum_k|a_ik|).
    Working with the exponent-normalized magnitudes (a_n, b_n <= 1) this
    fits into half of the contract bound 2k * 2**-105 * sum|terms| iff
        c_n_i + r_n_j <= 4k * s_n_ij
    where c_n / r_n are row/column sums and s_n = a_n @ b_n estimates the
    normalized sum|terms| (one float64 GEMM; its own rounding is far below
    the factor-2 slack). s_n == 0 means every product is exactly zero,
    which the scheme reproduces exactly.
    """
    e_a = torch.frexp(x.hi.abs().amax(dim=1, keepdim=True)).exponent
    e_b = torch.frexp(y.hi.abs().amax(dim=0, keepdim=True)).exponent
    a_n = torch.ldexp(x.hi.abs(), -e_a)
    b_n = torch.ldexp(y.hi.abs(), -e_b)
    # The estimate only needs to hold up to the factor-2 slack, so a
    # float32 GEMM suffices; TF32 is disabled around it because its
    # ~2**-10 relative error would not. float32 underflow of tiny
    # products only makes the check more conservative.
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        s_n = (a_n.float() @ b_n.float()).double()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
    c_n = a_n.sum(dim=1, keepdim=True)
    r_n = b_n.sum(dim=0, keepdim=True)
    k = x.hi.size(1)
    ok = (c_n + r_n <= 4.0 * k * s_n) | (s_n == 0)
    return bool(ok.all().item())


def mm(x, y):
    """DD matrix product via the Ozaki scheme. CUDA, finite inputs only."""
    from . import core

    core._require_f64(x.hi, x.lo, y.hi, y.lo)
    if x.hi.dim() != 2 or y.hi.dim() != 2 or x.hi.size(1) != y.hi.size(0):
        raise ValueError("ozaki.mm expects 2-D operands with matching k")
    if not x.hi.is_cuda:
        raise ValueError("ozaki.mm is CUDA-only")
    n, k = x.hi.shape
    m = y.hi.shape[1]
    if k > _MAX_K:
        raise ValueError(f"k={k} exceeds the int32-exactness limit {_MAX_K}")
    if not _contract_ok(x, y):
        raise ValueError(
            "operand dynamic range exceeds the Ozaki slice coverage; "
            "use dd.mm, which falls back to the FP64 kernel"
        )

    n_p = max(n, _MIN_DIM)
    m_p = max(m, _MIN_DIM)
    k_p = max(-(-k // 8) * 8, _MIN_DIM)
    a = _pad(core, x, n_p, k_p)
    b = _pad(core, y, k_p, m_p)

    a_digits, e_a = _digits(core, a, reduce_dim=1)  # (S, n_p, k_p), (n_p, 1)
    b_digits, e_b = _digits(core, b, reduce_dim=0)  # (S, k_p, m_p), (1, m_p)
    # Layout (k_p, S*m_p): one GEMM per A-slice covers all B-slices.
    b_stack = b_digits.transpose(0, 1).reshape(k_p, _NUM_SLICES * m_p)

    device = x.hi.device
    levels = torch.zeros(_LEVELS, n_p, m_p, dtype=torch.float64, device=device)
    idx = torch.arange(_NUM_SLICES, device=device)
    for s in range(_NUM_SLICES):
        prod = torch._int_mm(a_digits[s], b_stack)  # (n_p, S*m_p) int32, exact
        prod = prod.view(n_p, _NUM_SLICES, m_p).to(torch.float64)
        # Sums of <= _NUM_SLICES int32 values stay exact in float64.
        levels.index_add_(0, idx + s, prod.permute(1, 0, 2))

    ef = e_a.to(torch.int64) + e_b.to(torch.int64)  # (n_p, m_p)
    if native.is_enabled():
        oh, ol = torch.ops.torch_dd.ozaki_acc(
            levels.view(_LEVELS, n_p * m_p),
            ef.to(torch.int32).reshape(-1).contiguous(),
            _SLICE_BITS,
        )
        acc = core.DD(oh.view(n_p, m_p), ol.view(n_p, m_p))
    else:
        zero = torch.zeros(n_p, m_p, dtype=torch.float64, device=device)
        acc = core.DD(zero, torch.zeros_like(zero))
        for level in range(_LEVELS - 1, -1, -1):  # ascending magnitude
            e = ef - _SLICE_BITS * (level + 2)
            half = e >> 1
            # Two-step exact power-of-two scaling avoids float64 overflow
            # of the scale itself; each term is exact, only add_d rounds.
            term = levels[level] * _exp2i(half) * _exp2i(e - half)
            acc = core.add_d(acc, term)
    return core.DD(acc.hi[:n, :m].contiguous(), acc.lo[:n, :m].contiguous())


def _pad(core, mat, rows, cols):
    if mat.hi.shape == (rows, cols):
        return core.DD(mat.hi.contiguous(), mat.lo.contiguous())
    hi = mat.hi.new_zeros(rows, cols)
    lo = mat.hi.new_zeros(rows, cols)
    hi[: mat.hi.size(0), : mat.hi.size(1)] = mat.hi
    lo[: mat.hi.size(0), : mat.hi.size(1)] = mat.lo
    return core.DD(hi, lo)


def _digits(core, mat, reduce_dim):
    """Split into signed 6-bit digits with a shared exponent per row/column.

    The scaled residual r starts with |r| < 1 and every extraction step is
    an exact DD operation, so after _NUM_SLICES steps the digits represent
    the input to at least 108 bits. Digit magnitudes never exceed 64.
    """
    mu = mat.hi.abs().amax(dim=reduce_dim, keepdim=True)
    exp = torch.frexp(mu).exponent  # int32; 0 where mu == 0
    if native.is_enabled():
        e_full = exp.expand_as(mat.hi).contiguous()
        d = torch.ops.torch_dd.ozaki_slice(
            mat.hi, mat.lo, e_full, _NUM_SLICES, _SLICE_BITS
        )
        return d.view(_NUM_SLICES, *mat.hi.shape), exp
    r = core.DD(torch.ldexp(mat.hi, -exp), torch.ldexp(mat.lo, -exp))
    digits = torch.empty(
        _NUM_SLICES, *mat.hi.shape, dtype=torch.int8, device=mat.hi.device
    )
    step = float(1 << _SLICE_BITS)
    for t in range(_NUM_SLICES):
        r = core.DD(r.hi * step, r.lo * step)
        c = torch.round(r.hi)
        digits[t] = c.to(torch.int8)
        r = core.add_d(r, -c)
    return digits, exp


def _exp2i(e: Tensor) -> Tensor:
    """Exact 2**e as float64 for integer e, clamped to the normal range."""
    e = torch.clamp(e, min=-1022, max=1022)
    return ((e + 1023) << 52).view(torch.float64)
