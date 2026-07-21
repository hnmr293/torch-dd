"""Tests for the Ozaki-scheme mm (INT8 tensor-core path, CUDA only).

The scheme splits each DD entry into 6-bit signed digits with row/column
shared exponents, computes all digit-pair products exactly with int8
GEMMs (int32 accumulate), and reconstructs the result level by level in
DD. Accuracy must satisfy the same O(k * 2**-105 * sum|terms|) contract
as the FP64 kernel; results are NOT bit-identical to it.
"""

import mpmath
import pytest
import torch

from torch_dd import core, ozaki

from helpers import dd_to_mp, rand_dd

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not ozaki.is_available(),
    reason="CUDA and torch._int_mm are required",
)


def _mm_refs_and_bounds(a, b, n, k, m, coeff=2):
    a_mp = _rows(a)
    b_mp = _rows(b)
    refs, bounds = [], []
    for i in range(n):
        for j in range(m):
            terms = [a_mp[i][kk] * b_mp[kk][j] for kk in range(k)]
            refs.append(sum(terms, mpmath.mpf(0)))
            bounds.append(coeff * k * 2.0**-105 * float(sum(abs(t) for t in terms)))
    return refs, bounds


def _assert_mm_within(c, refs, bounds):
    __tracebackhide__ = True
    vals = dd_to_mp(c)
    for v, r, bound in zip(vals, refs, bounds):
        assert abs(float(v - r)) <= max(bound, 1e-320)


def _rows(x):
    his = x.hi.cpu().tolist()
    los = x.lo.cpu().tolist()
    return [
        [mpmath.mpf(h) + mpmath.mpf(l) for h, l in zip(rh, rl)]
        for rh, rl in zip(his, los)
    ]


def _rand_mat(rows, cols, gen, emin, emax, seed_shift=0):
    flat = rand_dd(rows * cols, gen, emin, emax, "cuda")
    return core._DD(flat.hi.reshape(rows, cols), flat.lo.reshape(rows, cols))


def test_accuracy_random():
    gen = torch.Generator().manual_seed(100)
    a = _rand_mat(8, 512, gen, -10, 10)
    b = _rand_mat(512, 8, gen, -10, 10)
    c = ozaki.mm(a, b)
    refs, bounds = _mm_refs_and_bounds(a, b, 8, 512, 8)
    _assert_mm_within(c, refs, bounds)


def test_accuracy_random_python_fallback():
    # Without the native extension the slice/accumulate steps run as torch
    # op loops; accuracy must be unchanged.
    from torch_dd import native

    gen = torch.Generator().manual_seed(108)
    a = _rand_mat(8, 256, gen, -6, 6)
    b = _rand_mat(256, 8, gen, -6, 6)
    prev = native.is_enabled()
    native.enable(False)
    try:
        c = ozaki.mm(a, b)
    finally:
        native.enable(prev)
    refs, bounds = _mm_refs_and_bounds(a, b, 8, 256, 8)
    _assert_mm_within(c, refs, bounds)


def test_moderate_dynamic_range():
    # Spread the contract check accepts: same exponent scale per row/col
    # with full mantissa variation and mixed signs.
    gen = torch.Generator().manual_seed(101)
    a = _rand_mat(6, 128, gen, -3, 3)
    b = _rand_mat(128, 6, gen, -3, 3)
    c = ozaki.mm(a, b)
    refs, bounds = _mm_refs_and_bounds(a, b, 6, 128, 6)
    _assert_mm_within(c, refs, bounds)


def test_wide_dynamic_range_rejected():
    # Entries below rowmax * 2**-108 vanish from the slices and would
    # violate the accuracy contract: the direct API must refuse, and the
    # router must fall back to the FP64 kernel.
    gen = torch.Generator().manual_seed(107)
    a = _rand_mat(256, 512, gen, -60, 60)
    b = _rand_mat(512, 256, gen, -60, 60)
    assert not ozaki.should_use(a, b)
    with pytest.raises(ValueError):
        ozaki.mm(a, b)
    c = core.mm(a, b)  # routed: must go through the FP64 kernel and succeed
    assert torch.isfinite(c.hi).all()


def test_dd_tail_preserved():
    # Entries 1 + 2**-60: the result must carry the cross terms far below
    # float64 resolution, proving the full 106-bit path works.
    n = 24
    one = torch.ones(n, n, dtype=torch.float64, device="cuda")
    a = core.from_hilo(one, torch.full_like(one, 2.0**-60))
    c = ozaki.mm(a, a)
    ref = n * (1 + mpmath.mpf(2) ** -60) ** 2
    vals = dd_to_mp(c)
    for v in vals:
        assert abs(float((v - ref) / ref)) <= n * 2.0**-104


def test_small_integers_exact():
    # Small integer matrices: every stage (digits, int GEMM, level sums,
    # final adds) is exact, so the result must be exactly correct.
    gen = torch.Generator().manual_seed(102)
    a_i = torch.randint(-50, 51, (20, 40), generator=gen).double().cuda()
    b_i = torch.randint(-50, 51, (40, 20), generator=gen).double().cuda()
    c = ozaki.mm(core.from_tensor(a_i), core.from_tensor(b_i))
    ref = a_i.cpu().long() @ b_i.cpu().long()
    assert (c.hi.cpu().long() == ref).all()
    assert (c.lo == 0).all()


def test_zero_rows_and_columns():
    gen = torch.Generator().manual_seed(103)
    a = _rand_mat(8, 64, gen, -5, 5)
    b = _rand_mat(64, 8, gen, -5, 5)
    a.hi[3].zero_()
    a.lo[3].zero_()
    b.hi[:, 5].zero_()
    b.lo[:, 5].zero_()
    c = ozaki.mm(a, b)
    assert (c.hi[3] == 0).all() and (c.lo[3] == 0).all()
    assert (c.hi[:, 5] == 0).all() and (c.lo[:, 5] == 0).all()
    refs, bounds = _mm_refs_and_bounds(a, b, 8, 64, 8)
    _assert_mm_within(c, refs, bounds)


def test_padding_shapes():
    # n, m below the _int_mm minimum and k not a multiple of 8 must be
    # handled by exact zero padding.
    # Narrow exponent range: this test exercises the padding mechanics,
    # not the dynamic-range contract check.
    gen = torch.Generator().manual_seed(104)
    for n, k, m in [(2, 7, 3), (4, 100, 5), (17, 33, 19)]:
        a = _rand_mat(n, k, gen, -2, 2)
        b = _rand_mat(k, m, gen, -2, 2)
        c = ozaki.mm(a, b)
        assert c.hi.shape == (n, m)
        refs, bounds = _mm_refs_and_bounds(a, b, n, k, m)
        _assert_mm_within(c, refs, bounds)


def test_core_mm_routes_and_falls_back():
    # 256*512*256 is above the routing work threshold.
    gen = torch.Generator().manual_seed(105)
    a = _rand_mat(256, 512, gen, -10, 10)
    b = _rand_mat(512, 256, gen, -10, 10)
    # Both the routed (default) and forced-kernel results must satisfy the
    # accuracy contract on a sample of entries.
    c_routed = core.mm(a, b)
    prev = ozaki.is_enabled()
    ozaki.enable(False)
    try:
        c_kernel = core.mm(a, b)
    finally:
        ozaki.enable(prev)
    a_sub = core._DD(a.hi[:2], a.lo[:2])
    b_sub = core._DD(b.hi[:, :2].contiguous(), b.lo[:, :2].contiguous())
    refs, bounds = _mm_refs_and_bounds(a_sub, b_sub, 2, 512, 2)
    for c in (c_routed, c_kernel):
        sub = core._DD(c.hi[:2, :2], c.lo[:2, :2])
        _assert_mm_within(sub, refs, bounds)


def test_row_count_not_multiple_of_32():
    # n = 272 = 16*17 is not a multiple of 32. torch._int_mm rejects that row
    # count on this hardware (cuBLASLt int8 IMMA needs the n dimension
    # 32-aligned), so the INT8 engine must pad the rows up to a multiple of 32
    # and slice the result back. This is the shape an MLP layer produced in
    # examples/train_mnist.py.
    gen = torch.Generator().manual_seed(160)
    a = _rand_mat(272, 784, gen, -3, 3)
    b = _rand_mat(784, 128, gen, -3, 3)
    c = ozaki.mm(a, b)
    assert c.hi.shape == (272, 128)
    a_sub = core._DD(a.hi[:3], a.lo[:3])
    b_sub = core._DD(b.hi[:, :3].contiguous(), b.lo[:, :3].contiguous())
    refs, bounds = _mm_refs_and_bounds(a_sub, b_sub, 3, 784, 3)
    _assert_mm_within(core._DD(c.hi[:3, :3], c.lo[:3, :3]), refs, bounds)


def test_core_mm_falls_back_on_int_mm_runtime_error(monkeypatch):
    # A RuntimeError from the INT8 engine (e.g. an unexpected cuBLAS shape the
    # hardware rejects) must be caught by core.mm, which then transparently
    # uses the FP64 kernel rather than propagating the error.
    from torch_dd import core
    from torch_dd import ozaki as ozaki_mod

    gen = torch.Generator().manual_seed(161)
    a = _rand_mat(256, 512, gen, -5, 5)
    b = _rand_mat(512, 256, gen, -5, 5)
    assert ozaki_mod.should_use(a, b)

    def boom(x, y):
        raise RuntimeError("simulated CUBLAS_STATUS_NOT_SUPPORTED")

    monkeypatch.setattr(ozaki_mod, "_mm_checked", boom)
    c = core.mm(a, b)  # must not raise
    a_sub = core._DD(a.hi[:2], a.lo[:2])
    b_sub = core._DD(b.hi[:, :2].contiguous(), b.lo[:, :2].contiguous())
    refs, bounds = _mm_refs_and_bounds(a_sub, b_sub, 2, 512, 2)
    _assert_mm_within(core._DD(c.hi[:2, :2], c.lo[:2, :2]), refs, bounds)


def test_nonfinite_falls_back_to_kernel():
    # Above the routing threshold, so the finiteness check is what forces
    # the fallback to the FP64 kernel.
    gen = torch.Generator().manual_seed(106)
    a = _rand_mat(256, 512, gen, -5, 5)
    b = _rand_mat(512, 256, gen, -5, 5)
    a.hi[0, 0] = float("inf")
    c = core.mm(a, b)
    assert torch.isinf(c.hi[0]).any() or torch.isnan(c.hi[0]).any()
    assert torch.isfinite(c.hi[1:]).all()


# ------------------------------------------------------------ boundary values


def test_work_threshold_boundary():
    # 境界値: the CUDA router engages iff n*k*m >= _MIN_WORK_CUDA (2**24). With
    # n = m = 256 the work is 65536*k, so k = 256 hits exactly 2**24 (routes)
    # and k = 255 is one step below (refuses). Only should_use is exercised.
    assert ozaki._MIN_WORK_CUDA == 1 << 24
    gen = torch.Generator().manual_seed(140)
    n = m = 256
    below_a = _rand_mat(n, 255, gen, -2, 2)
    below_b = _rand_mat(255, m, gen, -2, 2)
    assert 256 * 255 * 256 < ozaki._MIN_WORK_CUDA
    assert not ozaki.should_use(below_a, below_b)
    at_a = _rand_mat(n, 256, gen, -2, 2)
    at_b = _rand_mat(256, m, gen, -2, 2)
    assert 256 * 256 * 256 == ozaki._MIN_WORK_CUDA
    assert ozaki.should_use(at_a, at_b)


def test_core_route_checks_contract_once(monkeypatch):
    gen = torch.Generator().manual_seed(164)
    a = _rand_mat(256, 256, gen, -2, 2)
    b = _rand_mat(256, 256, gen, -2, 2)
    original = ozaki._contract_ok
    calls = 0

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(ozaki, "_contract_ok", counted)
    core.mm(a, b)
    assert calls == 1

    calls = 0
    ozaki.mm(a, b)
    assert calls == 1


def test_k_exceeds_int32_limit_rejected():
    # 境界値/異常系: k > _MAX_K breaks the int32 accumulation exactness. The
    # router must refuse (short-circuit, before the contract sync) and the
    # direct API must raise, even though the operands are otherwise clean.
    assert ozaki._MAX_K == (1 << 31) >> 12
    k = ozaki._MAX_K + 1
    one = torch.ones(1, k, dtype=torch.float64, device="cuda")
    a = core.from_tensor(one)
    b = core.from_tensor(one.t().contiguous())
    assert not ozaki.should_use(a, b)
    with pytest.raises(ValueError):
        ozaki.mm(a, b)


def test_router_respects_enable_flag():
    # 境界値/正常系: a work-eligible, well-conditioned pair routes only while
    # the Ozaki paths are enabled; enable(False) makes should_use refuse.
    gen = torch.Generator().manual_seed(141)
    a = _rand_mat(256, 512, gen, -5, 5)
    b = _rand_mat(512, 256, gen, -5, 5)
    assert ozaki.should_use(a, b)
    prev = ozaki.is_enabled()
    ozaki.enable(False)
    try:
        assert not ozaki.should_use(a, b)
    finally:
        ozaki.enable(prev)
    assert ozaki.should_use(a, b)


def test_padding_at_int_mm_minimums():
    # 境界値: _int_mm needs n, m > 16 and k a positive multiple of 8; the engine
    # pads to n_p = max(n, 32), m_p = max(m, 32), k_p = max(ceil(k/8)*8, 32).
    # Since _MIN_DIM (32) is the floor, all of n, m, k get lifted to >= 32 here.
    # Cover k = 1, 8 (already a multiple), 9 (non-multiple), 40 (> floor), and
    # n/m at 16 (strict minimum), 17, 32 (pad floor). Padding is exact zeros, so
    # accuracy must hold at the contract.
    assert ozaki._MIN_DIM == 32
    gen = torch.Generator().manual_seed(142)
    for n, k, m in [
        (16, 8, 16),  # n, m at the strict _int_mm minimum; k an exact multiple
        (17, 1, 17),  # k = 1 (smallest inner dim), narrow rows
        (16, 9, 32),  # k = 9 not a multiple of 8; n at minimum, m at pad floor
        (32, 40, 16),  # k = 40 (5*8) above the floor; n at pad floor, m at min
    ]:
        a = _rand_mat(n, k, gen, -2, 2)
        b = _rand_mat(k, m, gen, -2, 2)
        c = ozaki.mm(a, b)
        assert c.hi.shape == (n, m)
        refs, bounds = _mm_refs_and_bounds(a, b, n, k, m)
        _assert_mm_within(c, refs, bounds)
