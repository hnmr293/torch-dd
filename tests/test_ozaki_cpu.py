"""Tests for the CPU Ozaki-scheme mm (float64-slice / DGEMM path).

The CPU variant follows the original Ozaki-Ogita-Oishi-Rump construction:
DD entries become integer-valued float64 slices of beta bits, with beta
chosen so pairwise slice DGEMMs accumulate exactly in the 53-bit
significand. Coverage is ~126 bits, so the dynamic-range precondition is
about 2**16 looser than the INT8 path's.
"""

import mpmath
import pytest
import torch

import torch_dd as dd
from torch_dd import ozaki

from helpers import dd_to_mp, rand_dd


def _rows(x):
    his = x.hi.cpu().tolist()
    los = x.lo.cpu().tolist()
    return [
        [mpmath.mpf(h) + mpmath.mpf(l) for h, l in zip(rh, rl)]
        for rh, rl in zip(his, los)
    ]


def _refs_bounds(a, b, n, k, m, coeff=2):
    a_mp = _rows(a)
    b_mp = _rows(b)
    refs, bounds = [], []
    for i in range(n):
        for j in range(m):
            terms = [a_mp[i][kk] * b_mp[kk][j] for kk in range(k)]
            refs.append(sum(terms, mpmath.mpf(0)))
            bounds.append(coeff * k * 2.0**-105 * float(sum(abs(t) for t in terms)))
    return refs, bounds


def _assert_within(c, refs, bounds):
    __tracebackhide__ = True
    for v, r, bound in zip(dd_to_mp(c), refs, bounds):
        assert abs(float(v - r)) <= max(bound, 1e-320)


def _mat(rows, cols, gen, emin, emax):
    flat = rand_dd(rows * cols, gen, emin, emax, "cpu")
    return dd.DD(flat.hi.reshape(rows, cols), flat.lo.reshape(rows, cols))


def test_accuracy_random():
    gen = torch.Generator().manual_seed(120)
    a = _mat(8, 512, gen, -10, 10)
    b = _mat(512, 8, gen, -10, 10)
    c = ozaki.mm(a, b)
    refs, bounds = _refs_bounds(a, b, 8, 512, 8)
    _assert_within(c, refs, bounds)


def test_wider_range_than_int8_accepted():
    # Outputs dominated by 2**-20-scale products while both operands hold
    # O(1) entries: the truncation-to-contract ratio is ~2**12, which the
    # INT8 path's budget rejects but the ~126-bit CPU coverage accepts.
    k = 128
    a = torch.full((2, k), 2.0**-20, dtype=torch.float64)
    a[:, 0] = 1.0
    b = torch.full((k, 2), 2.0**-25, dtype=torch.float64)
    b[-1, :] = 1.0
    x = dd.from_tensor(a)
    y = dd.from_tensor(b)
    c = ozaki.mm(x, y)
    refs, bounds = _refs_bounds(x, y, 2, k, 2)
    _assert_within(c, refs, bounds)
    if torch.cuda.is_available() and ozaki.is_available():
        with pytest.raises(ValueError):
            ozaki.mm(dd.from_tensor(a.cuda()), dd.from_tensor(b.cuda()))


def test_extreme_range_rejected():
    gen = torch.Generator().manual_seed(122)
    a = _mat(64, 256, gen, -300, 300)
    b = _mat(256, 64, gen, -300, 300)
    assert not ozaki.should_use(a, b)
    with pytest.raises(ValueError):
        ozaki.mm(a, b)


def test_dd_tail_preserved():
    n = 24
    one = torch.ones(n, n, dtype=torch.float64)
    a = dd.from_hilo(one, torch.full_like(one, 2.0**-60))
    c = ozaki.mm(a, a)
    ref = n * (1 + mpmath.mpf(2) ** -60) ** 2
    for v in dd_to_mp(c):
        assert abs(float((v - ref) / ref)) <= n * 2.0**-104


def test_small_integers_exact():
    gen = torch.Generator().manual_seed(123)
    a_i = torch.randint(-50, 51, (20, 40), generator=gen).double()
    b_i = torch.randint(-50, 51, (40, 20), generator=gen).double()
    c = ozaki.mm(dd.from_tensor(a_i), dd.from_tensor(b_i))
    ref = a_i.long() @ b_i.long()
    assert (c.hi.long() == ref).all()
    assert (c.lo == 0).all()


def test_zero_rows_and_large_k():
    # k = 1000 exercises the k-dependent slice width; a zero row must stay
    # exactly zero.
    gen = torch.Generator().manual_seed(124)
    a = _mat(4, 1000, gen, -5, 5)
    b = _mat(1000, 4, gen, -5, 5)
    a.hi[2].zero_()
    a.lo[2].zero_()
    c = ozaki.mm(a, b)
    assert (c.hi[2] == 0).all() and (c.lo[2] == 0).all()
    refs, bounds = _refs_bounds(a, b, 4, 1000, 4)
    _assert_within(c, refs, bounds)


def test_core_mm_routes_on_cpu():
    # Above the CPU work threshold (2**26) dd.mm must route through the
    # DGEMM path and still satisfy the contract.
    gen = torch.Generator().manual_seed(125)
    a = _mat(512, 512, gen, -10, 10)
    b = _mat(512, 512, gen, -10, 10)
    assert ozaki.should_use(a, b)
    c_routed = dd.mm(a, b)
    prev = ozaki.is_enabled()
    ozaki.enable(False)
    try:
        c_kernel = dd.mm(a, b)
    finally:
        ozaki.enable(prev)
    a_sub = dd.DD(a.hi[:2], a.lo[:2])
    b_sub = dd.DD(b.hi[:, :2].contiguous(), b.lo[:, :2].contiguous())
    refs, bounds = _refs_bounds(a_sub, b_sub, 2, 512, 2)
    for c in (c_routed, c_kernel):
        sub = dd.DD(c.hi[:2, :2], c.lo[:2, :2])
        _assert_within(sub, refs, bounds)
