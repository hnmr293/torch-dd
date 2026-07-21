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

from torch_dd import core, ozaki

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
    return core._DD(flat.hi.reshape(rows, cols), flat.lo.reshape(rows, cols))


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
    x = core.from_tensor(a)
    y = core.from_tensor(b)
    c = ozaki.mm(x, y)
    refs, bounds = _refs_bounds(x, y, 2, k, 2)
    _assert_within(c, refs, bounds)
    if torch.cuda.is_available() and ozaki.is_available():
        with pytest.raises(ValueError):
            ozaki.mm(core.from_tensor(a.cuda()), core.from_tensor(b.cuda()))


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
    a = core.from_hilo(one, torch.full_like(one, 2.0**-60))
    c = ozaki.mm(a, a)
    ref = n * (1 + mpmath.mpf(2) ** -60) ** 2
    for v in dd_to_mp(c):
        assert abs(float((v - ref) / ref)) <= n * 2.0**-104


def test_small_integers_exact():
    gen = torch.Generator().manual_seed(123)
    a_i = torch.randint(-50, 51, (20, 40), generator=gen).double()
    b_i = torch.randint(-50, 51, (40, 20), generator=gen).double()
    c = ozaki.mm(core.from_tensor(a_i), core.from_tensor(b_i))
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
    # Above the CPU work threshold (2**26) core.mm must route through the
    # DGEMM path and still satisfy the contract.
    gen = torch.Generator().manual_seed(125)
    a = _mat(512, 512, gen, -10, 10)
    b = _mat(512, 512, gen, -10, 10)
    assert ozaki.should_use(a, b)
    c_routed = core.mm(a, b)
    prev = ozaki.is_enabled()
    ozaki.enable(False)
    try:
        c_kernel = core.mm(a, b)
    finally:
        ozaki.enable(prev)
    a_sub = core._DD(a.hi[:2], a.lo[:2])
    b_sub = core._DD(b.hi[:, :2].contiguous(), b.lo[:, :2].contiguous())
    refs, bounds = _refs_bounds(a_sub, b_sub, 2, 512, 2)
    for c in (c_routed, c_kernel):
        sub = core._DD(c.hi[:2, :2], c.lo[:2, :2])
        _assert_within(sub, refs, bounds)


# ------------------------------------------------------------ boundary values


def test_work_threshold_boundary():
    # 境界値: the CPU router engages iff n*k*m >= _MIN_WORK_CPU (2**26). With
    # n = m = 64 the work is 4096*k, so k = 16384 hits exactly 2**26 (routes)
    # and k = 16383 is one step below (refuses). Only should_use is exercised
    # (no full DD mm), so both branches are cheap.
    assert ozaki._MIN_WORK_CPU == 1 << 26
    gen = torch.Generator().manual_seed(126)
    n = m = 64
    # k just below the cutoff: work = 64*16383*64 < 2**26 -> refuse.
    below = _mat(n, 16383, gen, -2, 2)
    below_b = _mat(16383, m, gen, -2, 2)
    assert 64 * 16383 * 64 < ozaki._MIN_WORK_CPU
    assert not ozaki.should_use(below, below_b)
    # k at the cutoff: work = 64*16384*64 == 2**26 (not < threshold) -> route.
    at = _mat(n, 16384, gen, -2, 2)
    at_b = _mat(16384, m, gen, -2, 2)
    assert 64 * 16384 * 64 == ozaki._MIN_WORK_CPU
    assert ozaki.should_use(at, at_b)


def test_router_respects_enable_flag():
    # 境界値/正常系: a work-eligible, well-conditioned pair routes only while
    # the Ozaki paths are enabled; enable(False) must make should_use refuse
    # (so core.mm uses the FP64 kernel) without touching the operands.
    gen = torch.Generator().manual_seed(127)
    a = _mat(512, 512, gen, -5, 5)
    b = _mat(512, 512, gen, -5, 5)
    assert ozaki.should_use(a, b)
    prev = ozaki.is_enabled()
    ozaki.enable(False)
    try:
        assert not ozaki.should_use(a, b)
    finally:
        ozaki.enable(prev)
    assert ozaki.should_use(a, b)


def test_router_nonfinite_falls_back():
    # 異常系: above the work threshold, a single non-finite entry must make the
    # router refuse (finiteness sync) so core.mm falls back to the FP64 kernel,
    # which propagates inf/nan and stays finite on the clean rows.
    gen = torch.Generator().manual_seed(128)
    a = _mat(512, 512, gen, -5, 5)
    b = _mat(512, 512, gen, -5, 5)
    assert ozaki.should_use(a, b)
    a.hi[0, 0] = float("nan")
    assert not ozaki.should_use(a, b)
    c = core.mm(a, b)  # routed to the FP64 kernel
    assert (~torch.isfinite(c.hi[0])).any()
    assert torch.isfinite(c.hi[1:]).all()


def test_k_equals_one_direct():
    # 境界値: k = 1 is the smallest inner dimension. _f64_params gives beta = 26,
    # p = ceil(126/26) = 5; the single-term product must be reproduced within
    # the contract (here exactly, since each entry is one exact DD product).
    gen = torch.Generator().manual_seed(129)
    a = _mat(6, 1, gen, -8, 8)
    b = _mat(1, 5, gen, -8, 8)
    c = ozaki.mm(a, b)
    assert c.hi.shape == (6, 5)
    refs, bounds = _refs_bounds(a, b, 6, 1, 5)
    _assert_within(c, refs, bounds)


def test_k_not_multiple_of_eight_and_narrow_dims():
    # 境界値: the CPU path has no _int_mm padding constraints, but small n/m and
    # arbitrary k (not a multiple of 8) must still be handled exactly by the
    # slice construction. k = 1 already covered; here mix odd k with 1-wide dims.
    gen = torch.Generator().manual_seed(130)
    for n, k, m in [(1, 3, 1), (2, 7, 3), (1, 17, 4), (5, 33, 1)]:
        a = _mat(n, k, gen, -2, 2)
        b = _mat(k, m, gen, -2, 2)
        c = ozaki.mm(a, b)
        assert c.hi.shape == (n, m)
        refs, bounds = _refs_bounds(a, b, n, k, m)
        _assert_within(c, refs, bounds)


def test_zero_column_stays_zero():
    # 境界値: a fully-zero output column (all of B's column is zero) must be an
    # exact DD zero, complementing the zero-row / large-k case above.
    gen = torch.Generator().manual_seed(131)
    a = _mat(6, 64, gen, -5, 5)
    b = _mat(64, 6, gen, -5, 5)
    b.hi[:, 4].zero_()
    b.lo[:, 4].zero_()
    c = ozaki.mm(a, b)
    assert (c.hi[:, 4] == 0).all() and (c.lo[:, 4] == 0).all()
    refs, bounds = _refs_bounds(a, b, 6, 64, 6)
    _assert_within(c, refs, bounds)


def test_large_k_slice_width_boundary():
    # 境界値: _f64_params sets beta = (53 - bit_length(k-1)) // 2, so beta drops
    # as k grows. At k = 4096, bit_length(4095) = 12 -> beta = 20; the exact
    # DGEMM slices must still reproduce the product within the contract. This
    # pins the k-dependent slice width used by the CPU engine.
    gen = torch.Generator().manual_seed(132)
    k = 4096
    a = _mat(3, k, gen, -5, 5)
    b = _mat(k, 3, gen, -5, 5)
    beta, p = ozaki._f64_params(k)
    assert beta == 20 and p == -(-126 // beta)
    c = ozaki.mm(a, b)
    refs, bounds = _refs_bounds(a, b, 3, k, 3)
    _assert_within(c, refs, bounds)
