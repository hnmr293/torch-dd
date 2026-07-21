"""Accuracy tests for DD math functions (sqrt, sum, mm) against mpmath."""

import mpmath
import pytest
import torch

from torch_dd import core

from helpers import assert_close_mp, dd_to_mp, rand_dd

# One Newton step from a float64 seed gives nearly full DD precision.
SQRT_TOL = 2.0**-100
# Tree reduction over n elements loses at most ~log2(n) * 2**-105 relative
# to the sum of absolute values.
SUM_TOL = 2.0**-95


def test_sqrt(device):
    gen = torch.Generator().manual_seed(30)
    x = rand_dd(256, gen, -100, 100, device)
    x = core.abs(x)
    refs = [mpmath.sqrt(v) for v in dd_to_mp(x)]
    assert_close_mp(core.sqrt(x), refs, SQRT_TOL)


def test_sqrt_zero_and_negative(device):
    x = core.from_tensor(
        torch.tensor([0.0, -1.0, 4.0], dtype=torch.float64, device=device)
    )
    r = core.sqrt(x)
    assert r.hi[0] == 0 and r.lo[0] == 0
    assert torch.isnan(r.hi[1])
    assert r.hi[2] == 2.0 and r.lo[2] == 0


def test_sqrt_perfect_squares_exact_hi(device):
    # 境界値: for perfect squares whose reciprocal-root seed 1/root is an exact
    # power of two, the Newton step is exact, so hi must be the exact integer
    # root with lo == 0 on every backend.
    roots = [1.0, 2.0, 16.0, 1024.0]
    sq = torch.tensor([r * r for r in roots], dtype=torch.float64, device=device)
    r = core.sqrt(core.from_tensor(sq))
    assert (r.hi == torch.tensor(roots, dtype=torch.float64, device=device)).all()
    assert (r.lo == 0).all()


def test_sqrt_perfect_squares_accurate(device):
    # 境界値: squares whose 1/root is not exactly representable (root=1e8, 1e-8)
    # still meet the DD accuracy bound. The reference is sqrt of the ACTUAL
    # stored float64 square (not the intended root), since 1e8**2 etc. round.
    roots = [3.0, 1.0e8, 1.0e-8]
    sq = torch.tensor([r * r for r in roots], dtype=torch.float64, device=device)
    x = core.from_tensor(sq)
    r = core.sqrt(x)
    refs = [mpmath.sqrt(v) for v in dd_to_mp(x)]
    assert_close_mp(r, refs, SQRT_TOL)


def test_sqrt_extreme_magnitudes(device):
    # 境界値: very large and very small (but normal) operands still meet the
    # Newton-step accuracy bound.
    vals = [1.0e-200, 1.0e-100, 1.0e100, 1.0e200, 2.0**-1000, 2.0**1000]
    x = core.from_tensor(torch.tensor(vals, dtype=torch.float64, device=device))
    r = core.sqrt(x)
    refs = [mpmath.sqrt(mpmath.mpf(v)) for v in vals]
    assert_close_mp(r, refs, SQRT_TOL)


def test_sum_all_positive(device):
    gen = torch.Generator().manual_seed(31)
    # 4097 = 2**12 + 1 exercises the odd-length carry path of the reduction.
    x = rand_dd(4097, gen, 0, 30, device)
    x = core.abs(x)
    ref = sum(dd_to_mp(x), mpmath.mpf(0))
    assert_close_mp(core.sum(x), [ref], SUM_TOL)


def test_sum_cancellation(device):
    # Large values cancel: a plain float64 sum would lose ~30 digits here.
    gen = torch.Generator().manual_seed(32)
    x = rand_dd(1000, gen, 40, 53, device)
    y = core.neg(x)
    both = core._DD(
        torch.cat([x.hi, y.hi, torch.ones(1, dtype=torch.float64, device=device)]),
        torch.cat([x.lo, y.lo, torch.zeros(1, dtype=torch.float64, device=device)]),
    )
    ref = sum(dd_to_mp(both), mpmath.mpf(0))
    assert ref == 1
    total = core.sum(both)
    # Absolute bound: n * 2**-105 * sum(|x_i|).
    abs_bound = 2001 * 2.0**-105 * float(sum(abs(v) for v in dd_to_mp(both)))
    got = float(total.hi.cpu()) + float(total.lo.cpu())
    assert abs(got - 1.0) <= abs_bound


def test_sum_single_element_is_identity(device):
    # 境界値: n == 1 must return the element unchanged (empty reduction loop).
    gen = torch.Generator().manual_seed(35)
    x = rand_dd(1, gen, -50, 50, device)
    s = core.sum(x)
    assert s.hi.shape == ()
    assert s.hi.item() == x.hi.item() and s.lo.item() == x.lo.item()


def test_sum_empty_is_zero(device):
    # 境界値: the sum of no elements is exactly 0 (both backends agree: the
    # native row kernel starts from {0, 0} and the tree path short-circuits).
    empty = core._DD(
        torch.zeros(0, dtype=torch.float64, device=device),
        torch.zeros(0, dtype=torch.float64, device=device),
    )
    s = core.sum(empty)
    assert s.hi.shape == ()
    assert s.hi.item() == 0.0 and s.lo.item() == 0.0


def test_sum_dim(device):
    gen = torch.Generator().manual_seed(33)
    flat = rand_dd(3 * 257, gen, -20, 20, device)
    x = core._DD(flat.hi.reshape(3, 257), flat.lo.reshape(3, 257))
    s = core.sum(x, dim=1)
    assert s.hi.shape == (3,)
    rows = [sum(row, mpmath.mpf(0)) for row in _rows_to_mp(x)]
    assert_close_mp(s, rows, SUM_TOL)
    s0 = core.sum(x, dim=0)
    assert s0.hi.shape == (257,)
    sk = core.sum(x, dim=1, keepdim=True)
    assert sk.hi.shape == (3, 1)
    assert (sk.hi.reshape(3) == s.hi).all() and (sk.lo.reshape(3) == s.lo).all()


def test_sum_negative_dim(device):
    # 境界値: a negative dim must normalize to the same axis as its positive
    # counterpart (dim % ndim), giving identical results.
    gen = torch.Generator().manual_seed(36)
    flat = rand_dd(4 * 9, gen, -20, 20, device)
    x = core._DD(flat.hi.reshape(4, 9), flat.lo.reshape(4, 9))
    s_neg = core.sum(x, dim=-1)
    s_pos = core.sum(x, dim=1)
    assert s_neg.hi.shape == (4,)
    assert (s_neg.hi == s_pos.hi).all() and (s_neg.lo == s_pos.lo).all()
    s_neg0 = core.sum(x, dim=-2)
    s_pos0 = core.sum(x, dim=0)
    assert (s_neg0.hi == s_pos0.hi).all() and (s_neg0.lo == s_pos0.lo).all()


def test_mm(device):
    gen = torch.Generator().manual_seed(34)
    a_flat = rand_dd(5 * 7, gen, -20, 20, device)
    b_flat = rand_dd(7 * 4, gen, -20, 20, device)
    a = core._DD(a_flat.hi.reshape(5, 7), a_flat.lo.reshape(5, 7))
    b = core._DD(b_flat.hi.reshape(7, 4), b_flat.lo.reshape(7, 4))
    c = core.mm(a, b)
    assert c.hi.shape == (5, 4)
    a_mp = _rows_to_mp(a)
    b_mp = _rows_to_mp(b)
    refs = []
    bounds = []
    for i in range(5):
        for j in range(4):
            terms = [a_mp[i][k] * b_mp[k][j] for k in range(7)]
            refs.append(sum(terms, mpmath.mpf(0)))
            bounds.append(20 * 2.0**-105 * float(sum(abs(t) for t in terms)))
    vals = dd_to_mp(core._DD(c.hi.reshape(-1), c.lo.reshape(-1)))
    for v, r, bound in zip(vals, refs, bounds):
        assert abs(float(v - r)) <= bound


def test_mm_inner_dim_one(device):
    # 境界値: k == 1 is the degenerate contraction (single product per output
    # element); the result is just the outer product a[:,0] * b[0,:].
    gen = torch.Generator().manual_seed(37)
    a_flat = rand_dd(3 * 1, gen, -20, 20, device)
    b_flat = rand_dd(1 * 5, gen, -20, 20, device)
    a = core._DD(a_flat.hi.reshape(3, 1), a_flat.lo.reshape(3, 1))
    b = core._DD(b_flat.hi.reshape(1, 5), b_flat.lo.reshape(1, 5))
    c = core.mm(a, b)
    assert c.hi.shape == (3, 5)
    a_mp = _rows_to_mp(a)
    b_mp = _rows_to_mp(b)
    vals = dd_to_mp(core._DD(c.hi.reshape(-1), c.lo.reshape(-1)))
    idx = 0
    for i in range(3):
        for j in range(5):
            ref = a_mp[i][0] * b_mp[0][j]
            # A single DD product per output element: the QD mul bound
            # (7 * 2**-106) dominates; 2**-101 leaves headroom.
            bound = 2.0**-101 * float(abs(ref))
            assert abs(float(vals[idx] - ref)) <= bound
            idx += 1


def test_mm_rejects_non_2d(device):
    # 異常系: mm requires 2-D operands; 1-D or 3-D must raise ValueError.
    v = core.from_tensor(torch.ones(4, dtype=torch.float64, device=device))
    mat = core.from_tensor(torch.ones(4, 4, dtype=torch.float64, device=device))
    with pytest.raises(ValueError):
        core.mm(v, mat)
    with pytest.raises(ValueError):
        core.mm(mat, v)
    t3 = core.from_tensor(torch.ones(2, 3, 4, dtype=torch.float64, device=device))
    with pytest.raises(ValueError):
        core.mm(t3, t3)


def _rows_to_mp(x):
    rows_hi = x.hi.cpu().tolist()
    rows_lo = x.lo.cpu().tolist()
    return [
        [mpmath.mpf(h) + mpmath.mpf(l) for h, l in zip(rh, rl)]
        for rh, rl in zip(rows_hi, rows_lo)
    ]
