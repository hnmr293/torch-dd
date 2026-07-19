"""Accuracy tests for DD math functions (sqrt, sum, mm) against mpmath."""

import mpmath
import torch

import torch_dd as dd

from helpers import assert_close_mp, dd_to_mp, rand_dd

# One Newton step from a float64 seed gives nearly full DD precision.
SQRT_TOL = 2.0**-100
# Tree reduction over n elements loses at most ~log2(n) * 2**-105 relative
# to the sum of absolute values.
SUM_TOL = 2.0**-95


def test_sqrt(device):
    gen = torch.Generator().manual_seed(30)
    x = rand_dd(256, gen, -100, 100, device)
    x = dd.abs(x)
    refs = [mpmath.sqrt(v) for v in dd_to_mp(x)]
    assert_close_mp(dd.sqrt(x), refs, SQRT_TOL)


def test_sqrt_zero_and_negative(device):
    x = dd.from_tensor(torch.tensor([0.0, -1.0, 4.0], dtype=torch.float64, device=device))
    r = dd.sqrt(x)
    assert r.hi[0] == 0 and r.lo[0] == 0
    assert torch.isnan(r.hi[1])
    assert r.hi[2] == 2.0 and r.lo[2] == 0


def test_sum_all_positive(device):
    gen = torch.Generator().manual_seed(31)
    # 4097 = 2**12 + 1 exercises the odd-length carry path of the reduction.
    x = rand_dd(4097, gen, 0, 30, device)
    x = dd.abs(x)
    ref = sum(dd_to_mp(x), mpmath.mpf(0))
    assert_close_mp(dd.sum(x), [ref], SUM_TOL)


def test_sum_cancellation(device):
    # Large values cancel: a plain float64 sum would lose ~30 digits here.
    gen = torch.Generator().manual_seed(32)
    x = rand_dd(1000, gen, 40, 53, device)
    y = dd.neg(x)
    both = dd.DD(torch.cat([x.hi, y.hi, torch.ones(1, dtype=torch.float64, device=device)]),
                 torch.cat([x.lo, y.lo, torch.zeros(1, dtype=torch.float64, device=device)]))
    ref = sum(dd_to_mp(both), mpmath.mpf(0))
    assert ref == 1
    total = dd.sum(both)
    # Absolute bound: n * 2**-105 * sum(|x_i|).
    abs_bound = 2001 * 2.0**-105 * float(sum(abs(v) for v in dd_to_mp(both)))
    got = float(total.hi.cpu()) + float(total.lo.cpu())
    assert abs(got - 1.0) <= abs_bound


def test_sum_dim(device):
    gen = torch.Generator().manual_seed(33)
    flat = rand_dd(3 * 257, gen, -20, 20, device)
    x = dd.DD(flat.hi.reshape(3, 257), flat.lo.reshape(3, 257))
    s = dd.sum(x, dim=1)
    assert s.hi.shape == (3,)
    rows = [sum(row, mpmath.mpf(0)) for row in _rows_to_mp(x)]
    assert_close_mp(s, rows, SUM_TOL)
    s0 = dd.sum(x, dim=0)
    assert s0.hi.shape == (257,)
    sk = dd.sum(x, dim=1, keepdim=True)
    assert sk.hi.shape == (3, 1)
    assert (sk.hi.reshape(3) == s.hi).all() and (sk.lo.reshape(3) == s.lo).all()


def test_mm(device):
    gen = torch.Generator().manual_seed(34)
    a_flat = rand_dd(5 * 7, gen, -20, 20, device)
    b_flat = rand_dd(7 * 4, gen, -20, 20, device)
    a = dd.DD(a_flat.hi.reshape(5, 7), a_flat.lo.reshape(5, 7))
    b = dd.DD(b_flat.hi.reshape(7, 4), b_flat.lo.reshape(7, 4))
    c = dd.mm(a, b)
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
    vals = dd_to_mp(dd.DD(c.hi.reshape(-1), c.lo.reshape(-1)))
    for v, r, bound in zip(vals, refs, bounds):
        assert abs(float(v - r)) <= bound


def _rows_to_mp(x):
    rows_hi = x.hi.cpu().tolist()
    rows_lo = x.lo.cpu().tolist()
    return [
        [mpmath.mpf(h) + mpmath.mpf(l) for h, l in zip(rh, rl)]
        for rh, rl in zip(rows_hi, rows_lo)
    ]
