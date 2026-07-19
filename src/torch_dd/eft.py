"""Error-free transformation (EFT) primitives on float64 tensors.

Every expression in this module assumes that IEEE 754 binary64 rounding
(round-to-nearest-even) is applied after each individual operation.
Rewriting them into mathematically equivalent forms (reassociation,
contraction into FMA, common-subexpression elimination) destroys the error
terms and MUST NOT be done. Eager execution preserves this assumption
because every operation runs as an independent kernel.

Under torch.compile, the CUDA/Triton backend contracts mul+add chains into
FMA by default (ptxas fp fusion), which silently breaks two_prod. Set
``torch._inductor.config.emulate_precision_casts = True`` (this drives
Triton's ``enable_fp_fusion=False`` on torch 2.13) before compiling
functions built on this module. The Inductor CPU backend compiles with
``-ffp-contract=off`` by default and is safe.

References:
    - T. J. Dekker, "A floating-point technique for extending the available
      precision", Numerische Mathematik 18 (1971).
    - D. E. Knuth, The Art of Computer Programming, vol. 2, sec. 4.2.2.
    - Y. Hida, X. S. Li, D. H. Bailey, "Algorithms for quad-double precision
      floating point arithmetic" (2001). https://www.davidhbailey.com/dhbpapers/arith15.pdf
"""

import torch
from torch import Tensor

_SPLITTER = 134217729.0  # 2**27 + 1, Dekker's splitting constant
_SPLIT_THRESHOLD = 6.69692879491417e299  # 2**996; beyond this, split() would overflow
_SPLIT_SCALE_DOWN = 3.7252902984619140625e-09  # 2**-28
_SPLIT_SCALE_UP = 268435456.0  # 2**28
_BINADE_STEP = 1.4901161193847656e-08  # 2**-26, one ulp of a 26-bit significand


def two_sum(a: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
    """Return s = fl(a+b) and e such that a + b = s + e exactly (Knuth).

    Makes no assumption about the relative magnitudes of a and b.
    """
    s = a + b
    bb = s - a
    e = (a - (s - bb)) + (b - bb)
    return s, e


def quick_two_sum(a: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
    """Faster two_sum. The caller must guarantee |a| >= |b| or a == 0."""
    s = a + b
    e = b - (s - a)
    return s, e


def split(a: Tensor) -> tuple[Tensor, Tensor]:
    """Split a exactly into hi + lo with at most 26/27 significand bits each (Dekker).

    For |a| > 2**996 the internal multiplication would overflow, so those
    elements are scaled down by 2**-28 first and scaled back afterwards.
    Scaling by a power of two is exact, so the result is unchanged.

    For |a| >= 2**1024 * (1 - 2**-27) (a thin band up to DBL_MAX) the 26-bit
    rounding of hi lands on the next binade boundary and the scale-back would
    overflow to inf. Those elements are redistributed onto the truncated
    26-bit hi instead, which is equally exact: hi * (1 - 2**-26) has 26
    significand bits and the corresponding lo fits in 27 bits.
    """
    big = a.abs() > _SPLIT_THRESHOLD
    a_scaled = torch.where(big, a * _SPLIT_SCALE_DOWN, a)
    t = _SPLITTER * a_scaled
    hi = t - (t - a_scaled)
    lo = a_scaled - hi
    hi_out = torch.where(big, hi * _SPLIT_SCALE_UP, hi)
    lo_out = torch.where(big, lo * _SPLIT_SCALE_UP, lo)
    # Branchless top-binade fix-up: hi_alt is only meaningful (and only
    # selected) where hi_out overflowed, i.e. where hi is exactly the power
    # of two one binade above a_scaled.
    hi_alt = hi - hi * _BINADE_STEP
    lo_alt = a_scaled - hi_alt
    bumped = torch.isinf(hi_out)
    hi_out = torch.where(bumped, hi_alt * _SPLIT_SCALE_UP, hi_out)
    lo_out = torch.where(bumped, lo_alt * _SPLIT_SCALE_UP, lo_out)
    return hi_out, lo_out


def two_prod(a: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
    """Return p = fl(a*b) and e such that a * b = p + e exactly.

    Uses the Dekker-split variant because aten has no elementwise FMA
    (verified on torch 2.13).
    """
    p = a * b
    a_hi, a_lo = split(a)
    b_hi, b_lo = split(b)
    e = ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo
    return p, e
