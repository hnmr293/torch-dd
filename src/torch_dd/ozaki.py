"""Ozaki-scheme DD matrix multiplication (error-free splitting).

The scheme (Ozaki-Ogita-Oishi-Rump 2012) turns one high-precision matrix
product into a sum of error-free lower-precision products. Two engines are
implemented, selected by the operand device:

CUDA - INT8 tensor cores. Entries are normalized by shared row/column
exponents and split into 18 signed 6-bit digits; digit-pair products are
exact int8 GEMMs (``torch._int_mm``, int32 accumulation, exact for k up to
2**19); equal-weight levels are summed exactly in float64 and accumulated
into DD. This sidesteps the FP64 pipe (1:64 on consumer GPUs), which
profiling showed to be the mm bottleneck.

CPU - float64 slices and DGEMM (the original construction). Entries are
split into ``p = ceil(126 / beta)`` integer-valued slices of
``beta = (53 - ceil(log2 k)) / 2`` bits, so pairwise slice DGEMMs are
exact in the 53-bit significand; pairs are truncated at level s+u < p
(~p*(p+1)/2 DGEMMs) and accumulated into DD with exact scalar weights.
This rides the optimized BLAS instead of the scalar DD kernel and covers
~126 bits, so its dynamic-range precondition is ~2**16 looser than the
INT8 path's.

In both engines rounding occurs only in the final DD additions, so the
total error stays far inside the O(k * 2**-105 * sum|a_ik * b_kj|)
contract of dd.mm. Inputs whose dynamic range would break that contract
through slice truncation are rejected (dd.mm falls back to the FP64
kernel; the direct API raises).

Memory note: the CUDA path holds (2 * 18 - 1) float64 copies of the
output (~280 bytes per element); the CPU path holds 2 * p slices of the
inputs.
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
# Work thresholds (n*k*m) above which each path beats the FP64 kernel;
# measured on RTX 4070 / i7-13700 (see benchmarks/).
_MIN_WORK_CUDA = 1 << 24
_MIN_WORK_CPU = 1 << 26
# Target bit coverage of the CPU slices and its contract-budget exponent
# (126-bit coverage leaves 2**16 headroom over the 107-bit significand,
# with margin for the truncated pair levels).
_F64_TARGET_BITS = 126
_F64_BUDGET_POW = 16

_enabled = True


def is_available() -> bool:
    """True if the INT8 (CUDA) engine is available. The CPU engine only
    needs torch.mm and is always available."""
    return hasattr(torch, "_int_mm")


def enable(flag: bool) -> None:
    """Turn the Ozaki mm paths on/off (dd.mm then uses the FP64 kernel)."""
    global _enabled
    _enabled = flag


def is_enabled() -> bool:
    return _enabled


def should_use(x, y) -> bool:
    """Routing decision for core.mm. Includes host syncs (finiteness and
    the dynamic-range contract check)."""
    if not is_enabled():
        return False
    n, k = x.hi.shape
    m = y.hi.shape[1]
    if x.hi.is_cuda:
        if not is_available() or k > _MAX_K or n * k * m < _MIN_WORK_CUDA:
            return False
        budget = 0
    else:
        if n * k * m < _MIN_WORK_CPU:
            return False
        budget = _F64_BUDGET_POW
    finite = (
        torch.isfinite(x.hi).all()
        & torch.isfinite(x.lo).all()
        & torch.isfinite(y.hi).all()
        & torch.isfinite(y.lo).all()
    )
    return bool(finite.item()) and _contract_ok(x, y, budget)


def _contract_ok(x, y, budget_pow: int) -> bool:
    """Check that slice truncation stays within the dd.mm accuracy contract.

    Entries below rowmax * 2**-(coverage) (colmax for B) vanish from the
    slices, so per output element the truncation error is bounded by
        2**-(coverage - 1) * (2**E_i * sum_k|b_kj| + 2**F_j * sum_k|a_ik|).
    Working with the exponent-normalized magnitudes (a_n, b_n <= 1) this
    fits into half of the contract bound 2k * 2**-105 * sum|terms| iff
        c_n_i + r_n_j <= 4k * 2**budget_pow * s_n_ij
    with budget_pow = coverage - 108, where c_n / r_n are row/column sums
    and s_n = a_n @ b_n estimates the normalized sum|terms| (one float32
    GEMM; TF32 is disabled because its ~2**-10 error would eat the
    factor-2 slack, while float32 underflow only makes the check more
    conservative). s_n == 0 means every product is exactly zero, which
    the scheme reproduces exactly.
    """
    e_a = torch.frexp(x.hi.abs().amax(dim=1, keepdim=True)).exponent
    e_b = torch.frexp(y.hi.abs().amax(dim=0, keepdim=True)).exponent
    a_n = torch.ldexp(x.hi.abs(), -e_a)
    b_n = torch.ldexp(y.hi.abs(), -e_b)
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        s_n = (a_n.float() @ b_n.float()).double()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
    c_n = a_n.sum(dim=1, keepdim=True)
    r_n = b_n.sum(dim=0, keepdim=True)
    k = x.hi.size(1)
    ok = (c_n + r_n <= (4.0 * 2.0**budget_pow) * k * s_n) | (s_n == 0)
    return bool(ok.all().item())


def mm(x, y):
    """DD matrix product via the Ozaki scheme. Finite inputs only; raises
    when the operand dynamic range would break the accuracy contract."""
    return _mm_impl(x, y, contract_checked=False)


def _mm_checked(x, y):
    """Internal entry point after ``should_use`` validated the contract."""
    return _mm_impl(x, y, contract_checked=True)


def _mm_impl(x, y, contract_checked):
    from . import core

    core._require_f64(x.hi, x.lo, y.hi, y.lo)
    if x.hi.dim() != 2 or y.hi.dim() != 2 or x.hi.size(1) != y.hi.size(0):
        raise ValueError("ozaki.mm expects 2-D operands with matching k")
    if x.hi.is_cuda:
        return _mm_cuda(core, x, y, contract_checked)
    return _mm_cpu(core, x, y, contract_checked)


# ---------------------------------------------------------------- CUDA engine


def _mm_cuda(core, x, y, contract_checked=False):
    n, k = x.hi.shape
    m = y.hi.shape[1]
    if k > _MAX_K:
        raise ValueError(f"k={k} exceeds the int32-exactness limit {_MAX_K}")
    if not contract_checked and not _contract_ok(x, y, 0):
        raise ValueError(
            "operand dynamic range exceeds the Ozaki slice coverage; "
            "use dd.mm, which falls back to the FP64 kernel"
        )

    # torch._int_mm dispatches cuBLASLt's int8 IMMA kernel, which requires the
    # first operand's row count (n) to be a multiple of 32 (PyTorch only guards
    # n > 16, so an odd multiple of 16 such as 272 reaches cuBLAS and fails with
    # CUBLAS_STATUS_NOT_SUPPORTED). Pad the rows up to a multiple of 32.
    n_p = -(-n // 32) * 32
    m_p = max(m, _MIN_DIM)
    k_p = max(-(-k // 8) * 8, _MIN_DIM)
    a = _pad(core, x, n_p, k_p)
    b = _pad(core, y, k_p, m_p)

    a_digits, e_a = _digits_int8(core, a, reduce_dim=1)  # (S, n_p, k_p), (n_p, 1)
    b_digits, e_b = _digits_int8(core, b, reduce_dim=0)  # (S, k_p, m_p), (1, m_p)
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
        acc = core._DD(oh.view(n_p, m_p), ol.view(n_p, m_p))
    else:
        zero = torch.zeros(n_p, m_p, dtype=torch.float64, device=device)
        acc = core._DD(zero, torch.zeros_like(zero))
        for level in range(_LEVELS - 1, -1, -1):  # ascending magnitude
            e = ef - _SLICE_BITS * (level + 2)
            half = e >> 1
            # Two-step exact power-of-two scaling avoids float64 overflow
            # of the scale itself; each term is exact, only add_d rounds.
            term = levels[level] * _exp2i(half) * _exp2i(e - half)
            acc = core.add_d(acc, term)
    return core._DD(acc.hi[:n, :m].contiguous(), acc.lo[:n, :m].contiguous())


def _pad(core, mat, rows, cols):
    if mat.hi.shape == (rows, cols):
        return core._DD(mat.hi.contiguous(), mat.lo.contiguous())
    hi = mat.hi.new_zeros(rows, cols)
    lo = mat.hi.new_zeros(rows, cols)
    hi[: mat.hi.size(0), : mat.hi.size(1)] = mat.hi
    lo[: mat.hi.size(0), : mat.hi.size(1)] = mat.lo
    return core._DD(hi, lo)


def _digits_int8(core, mat, reduce_dim):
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
    r = core._DD(torch.ldexp(mat.hi, -exp), torch.ldexp(mat.lo, -exp))
    digits = torch.empty(
        _NUM_SLICES, *mat.hi.shape, dtype=torch.int8, device=mat.hi.device
    )
    step = float(1 << _SLICE_BITS)
    for t in range(_NUM_SLICES):
        r = core._DD(r.hi * step, r.lo * step)
        c = torch.round(r.hi)
        digits[t] = c.to(torch.int8)
        r = core.add_d(r, -c)
    return digits, exp


def _exp2i(e: Tensor) -> Tensor:
    """Exact 2**e as float64 for integer e, clamped to the normal range."""
    e = torch.clamp(e, min=-1022, max=1022)
    return ((e + 1023) << 52).view(torch.float64)


# ---------------------------------------------------------------- CPU engine


def _f64_params(k: int):
    """Slice width and count for exact pairwise DGEMMs at inner length k."""
    beta = (53 - max(k - 1, 1).bit_length()) // 2
    if beta < 4:
        raise ValueError(f"k={k} is too large for exact float64 slice products")
    p = -(-_F64_TARGET_BITS // beta)
    return beta, p


def _mm_cpu(core, x, y, contract_checked=False):
    if not contract_checked and not _contract_ok(x, y, _F64_BUDGET_POW):
        raise ValueError(
            "operand dynamic range exceeds the Ozaki slice coverage; "
            "use dd.mm, which falls back to the FP64 kernel"
        )
    k = x.hi.size(1)
    beta, p = _f64_params(k)
    a_digits, e_a = _digits_f64(core, x, reduce_dim=1, beta=beta, p=p)
    b_digits, e_b = _digits_f64(core, y, reduce_dim=0, beta=beta, p=p)

    zero = torch.zeros(x.hi.size(0), y.hi.size(1), dtype=torch.float64)
    acc = core._DD(zero, torch.zeros_like(zero))
    # Pairs beyond level p-1 fall below the coverage target and are
    # truncated (accounted for in the _contract_ok budget). Levels are
    # accumulated from the smallest magnitude upward; the scalar weights
    # are exact powers of two, so only add_d rounds.
    for q in range(p - 1, -1, -1):
        w = 2.0 ** (-beta * (q + 2))
        for s in range(max(0, q - p + 1), min(q, p - 1) + 1):
            prod = a_digits[s] @ b_digits[q - s]  # exact DGEMM
            acc = core.add_d(acc, prod * w)
    # Restore the shared exponents (exact power-of-two scalings).
    hi = torch.ldexp(torch.ldexp(acc.hi, e_a), e_b)
    lo = torch.ldexp(torch.ldexp(acc.lo, e_a), e_b)
    return core._DD(hi, lo)


def _digits_f64(core, mat, reduce_dim, beta, p):
    """Split into integer-valued float64 slices of beta bits each.

    Same exact extraction as the int8 variant, but the digits stay in
    float64 (magnitudes up to 2**beta, exactly representable).
    """
    mu = mat.hi.abs().amax(dim=reduce_dim, keepdim=True)
    exp = torch.frexp(mu).exponent  # int32; 0 where mu == 0
    r = core._DD(torch.ldexp(mat.hi, -exp), torch.ldexp(mat.lo, -exp))
    digits = torch.empty(p, *mat.hi.shape, dtype=torch.float64)
    step = float(1 << beta)
    for t in range(p):
        r = core._DD(r.hi * step, r.lo * step)
        c = torch.round(r.hi)
        digits[t] = c
        r = core.add_d(r, -c)
    return digits, exp
