"""Accuracy tests for DD arithmetic against 256-bit mpmath references."""

import math

import pytest
import torch
from mpmath import mpf

from torch_dd import core

from helpers import (
    ADD_TOL,
    DIV_TOL,
    MUL_TOL,
    assert_close_mp,
    dd_to_mp,
    rand_dd,
    rand_f64,
)

N = 256


def test_add(device):
    gen = torch.Generator().manual_seed(10)
    x = rand_dd(N, gen, -100, 100, device)
    y = rand_dd(N, gen, -100, 100, device)
    refs = [a + b for a, b in zip(dd_to_mp(x), dd_to_mp(y))]
    assert_close_mp(core.add(x, y), refs, ADD_TOL)


def test_add_cancellation(device):
    # y ~ -x with a perturbed lo part: the hi parts cancel exactly and the
    # result is ~2**-70 times smaller than the operands. The accurate add
    # must still meet its relative error bound.
    gen = torch.Generator().manual_seed(11)
    x = rand_dd(N, gen, -50, 50, device)
    y = core.from_hilo(-x.hi, -x.lo + x.hi * 2.0**-70)
    refs = [a + b for a, b in zip(dd_to_mp(x), dd_to_mp(y))]
    assert_close_mp(core.add(x, y), refs, ADD_TOL)


def test_sub(device):
    # General DD - DD accuracy: sub is add(x, neg(y)) and must meet the add bound.
    gen = torch.Generator().manual_seed(21)
    x = rand_dd(N, gen, -100, 100, device)
    y = rand_dd(N, gen, -100, 100, device)
    refs = [a - b for a, b in zip(dd_to_mp(x), dd_to_mp(y))]
    assert_close_mp(core.sub(x, y), refs, ADD_TOL)


def test_sub_self_is_exact_zero(device):
    gen = torch.Generator().manual_seed(12)
    x = rand_dd(N, gen, -100, 100, device)
    z = core.sub(x, x)
    assert (z.hi == 0).all() and (z.lo == 0).all()


def test_sub_small_tail(device):
    # (1 + 2**-60) - 1 must be exactly 2**-60: no bits may be lost.
    one = torch.ones(4, dtype=torch.float64, device=device)
    x = core.from_hilo(one, torch.full_like(one, 2.0**-60))
    z = core.sub(x, core.from_tensor(one))
    assert (z.hi == 2.0**-60).all() and (z.lo == 0).all()


def test_add_d(device):
    gen = torch.Generator().manual_seed(13)
    x = rand_dd(N, gen, -100, 100, device)
    d = rand_f64(N, gen, -100, 100).to(device)
    refs = [a + mpf(b) for a, b in zip(dd_to_mp(x), d.cpu().tolist())]
    assert_close_mp(core.add_d(x, d), refs, ADD_TOL)


def test_add_d_zero_is_exact(device):
    # Adding an exact float64 zero must not perturb a normalized DD.
    gen = torch.Generator().manual_seed(22)
    x = rand_dd(N, gen, -100, 100, device)
    z = torch.zeros(N, dtype=torch.float64, device=device)
    r = core.add_d(x, z)
    assert (r.hi == x.hi).all() and (r.lo == x.lo).all()


def test_mul(device):
    gen = torch.Generator().manual_seed(14)
    x = rand_dd(N, gen, -100, 100, device)
    y = rand_dd(N, gen, -100, 100, device)
    refs = [a * b for a, b in zip(dd_to_mp(x), dd_to_mp(y))]
    assert_close_mp(core.mul(x, y), refs, MUL_TOL)


def test_mul_d(device):
    gen = torch.Generator().manual_seed(15)
    x = rand_dd(N, gen, -100, 100, device)
    d = rand_f64(N, gen, -100, 100).to(device)
    refs = [a * mpf(b) for a, b in zip(dd_to_mp(x), d.cpu().tolist())]
    assert_close_mp(core.mul_d(x, d), refs, MUL_TOL)


def test_mul_by_power_of_two_is_exact(device):
    # Scaling a DD by an exact power of two only shifts the exponent, so both
    # words scale exactly with no rounding.
    gen = torch.Generator().manual_seed(23)
    x = rand_dd(N, gen, -100, 100, device)
    scale = torch.full((N,), 8.0, dtype=torch.float64, device=device)
    r = core.mul_d(x, scale)
    assert (r.hi == x.hi * 8.0).all() and (r.lo == x.lo * 8.0).all()


def test_mul_by_zero_is_zero(device):
    # DD * 0 (via mul with a zero DD) is exactly zero for finite operands.
    gen = torch.Generator().manual_seed(24)
    x = rand_dd(N, gen, -100, 100, device)
    zero = core.from_tensor(torch.zeros(N, dtype=torch.float64, device=device))
    r = core.mul(x, zero)
    assert (r.hi == 0).all() and (r.lo == 0).all()


def test_div(device):
    gen = torch.Generator().manual_seed(16)
    x = rand_dd(N, gen, -100, 100, device)
    y = rand_dd(N, gen, -100, 100, device)
    refs = [a / b for a, b in zip(dd_to_mp(x), dd_to_mp(y))]
    assert_close_mp(core.div(x, y), refs, DIV_TOL)


def test_div_self_is_one(device):
    # x / x must equal 1 to within the division bound (not necessarily exact,
    # since div is an approximate Newton/long-division scheme).
    gen = torch.Generator().manual_seed(25)
    x = rand_dd(N, gen, -100, 100, device)
    r = core.div(x, x)
    refs = [mpf(1) for _ in range(N)]
    assert_close_mp(r, refs, DIV_TOL)


def test_div_mul_roundtrip(device):
    # Large-scale on-device consistency check without mpmath in the loop.
    gen = torch.Generator().manual_seed(17)
    n = 50_000
    x = rand_dd(n, gen, -100, 100, device)
    y = rand_dd(n, gen, -100, 100, device)
    w = core.mul(core.div(x, y), y)
    diff = core.sub(w, x)
    rel = diff.hi.abs() / x.hi.abs()
    assert (rel <= 2.0**-98).all()


def test_neg_abs(device):
    gen = torch.Generator().manual_seed(18)
    x = rand_dd(N, gen, -100, 100, device)
    a = core.abs(x)
    assert (a.hi >= 0).all()
    positive = x.hi >= 0
    assert core.eq(a, x)[positive].all()
    assert core.eq(a, core.neg(x))[~positive].all()


def test_neg_negates_both_words(device):
    # neg must flip the sign of both hi and lo (not just hi), otherwise the
    # pair would no longer be normalized.
    gen = torch.Generator().manual_seed(26)
    x = rand_dd(N, gen, -100, 100, device)
    n = core.neg(x)
    assert (n.hi == -x.hi).all() and (n.lo == -x.lo).all()
    # Double negation is the identity.
    nn = core.neg(n)
    assert (nn.hi == x.hi).all() and (nn.lo == x.lo).all()


def test_abs_negates_lo_for_negative_hi(device):
    # For a normalized negative DD, abs must negate lo as well as hi so the
    # magnitude is exactly |hi + lo| = |hi| + |lo| representation preserved.
    hi = torch.tensor([-1.0, -2.0], dtype=torch.float64, device=device)
    lo = torch.tensor([2.0**-60, -(2.0**-60)], dtype=torch.float64, device=device)
    x = core._DD(hi, lo)
    a = core.abs(x)
    assert (a.hi == torch.tensor([1.0, 2.0], dtype=torch.float64, device=device)).all()
    assert (
        a.lo
        == torch.tensor([-(2.0**-60), 2.0**-60], dtype=torch.float64, device=device)
    ).all()


def test_add_inf_nan_propagation(device):
    # 異常系: a non-finite hi sum must fall back to the IEEE float64 result so
    # inf/nan propagate as they would in plain float64, with lo forced to 0.
    hi = torch.tensor(
        [math.inf, math.inf, -math.inf, math.nan, 1.0],
        dtype=torch.float64,
        device=device,
    )
    lo = torch.zeros_like(hi)
    x = core._DD(hi, lo)
    other_hi = torch.tensor(
        [1.0, -math.inf, -math.inf, 1.0, math.inf], dtype=torch.float64, device=device
    )
    y = core._DD(other_hi, torch.zeros_like(other_hi))
    r = core.add(x, y)
    # inf + 1 = inf; inf + (-inf) = nan; -inf + (-inf) = -inf; nan + 1 = nan;
    # 1 + inf = inf.
    assert r.hi[0] == math.inf
    assert math.isnan(r.hi[1].item())
    assert r.hi[2] == -math.inf
    assert math.isnan(r.hi[3].item())
    assert r.hi[4] == math.inf
    # lo is cleared on every special element.
    assert (r.lo == 0).all()


def test_add_d_inf_nan_propagation(device):
    # 異常系: add_d shares the same non-finite fallback as add.
    hi = torch.tensor([math.inf, -math.inf, 1.0], dtype=torch.float64, device=device)
    x = core._DD(hi, torch.zeros_like(hi))
    d = torch.tensor([1.0, math.inf, math.inf], dtype=torch.float64, device=device)
    r = core.add_d(x, d)
    assert r.hi[0] == math.inf
    assert math.isnan(r.hi[1].item())  # -inf + inf = nan
    assert r.hi[2] == math.inf
    assert (r.lo == 0).all()


def test_compare(device):
    gen = torch.Generator().manual_seed(19)
    x = rand_dd(N, gen, -100, 100, device)
    # delta is far above the DD ulp (~|x| * 2**-106), so y is strictly greater.
    delta = x.hi.abs() * 2.0**-80
    y = core.add_d(x, delta)
    assert core.lt(x, y).all() and core.gt(y, x).all()
    assert core.le(x, y).all() and core.ge(y, x).all()
    assert core.eq(x, x).all() and core.le(x, x).all() and core.ge(x, x).all()
    assert core.ne(x, y).all() and (~core.eq(x, y)).all()
    # Ordering must be decided by lo when the hi parts are equal.
    z = core._DD(x.hi, x.lo - x.hi.abs() * 2.0**-60)
    assert core.lt(z, x).all()


def test_compare_lo_tiebreak_both_directions(device):
    # 境界値: equal hi, lo decides ordering in both directions and eq requires
    # both words to match.
    hi = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float64, device=device)
    a = core._DD(
        hi,
        torch.tensor([0.0, 2.0**-60, -(2.0**-60)], dtype=torch.float64, device=device),
    )
    b = core._DD(hi, torch.tensor([0.0, 0.0, 0.0], dtype=torch.float64, device=device))
    # element 0: equal; element 1: a > b; element 2: a < b.
    assert core.eq(a, b).tolist() == [True, False, False]
    assert core.ne(a, b).tolist() == [False, True, True]
    assert core.lt(a, b).tolist() == [False, False, True]
    assert core.gt(a, b).tolist() == [False, True, False]
    assert core.le(a, b).tolist() == [True, False, True]
    assert core.ge(a, b).tolist() == [True, True, False]


def test_compare_total_order_consistency(device):
    # For distinct random pairs, exactly one of lt/gt holds and le/ge/eq/ne
    # are consistent with it.
    gen = torch.Generator().manual_seed(27)
    x = rand_dd(N, gen, -100, 100, device)
    # x.hi is never 0 (rand_dd mantissa in [0.5, 1.5)), so this delta is a
    # strictly positive shift far above the DD ulp: y > x for every element.
    y = core.add_d(x, x.hi.abs() * 2.0**-80)
    lt = core.lt(x, y)
    gt = core.gt(x, y)
    assert lt.all() and (~gt).all()
    assert (core.le(x, y) == (lt | core.eq(x, y))).all()
    assert (core.ge(x, y) == (gt | core.eq(x, y))).all()
    assert (core.ne(x, y) == ~core.eq(x, y)).all()


def test_broadcast(device):
    gen = torch.Generator().manual_seed(20)
    x = rand_dd(3, gen, -50, 50, device)
    y = rand_dd(4, gen, -50, 50, device)
    x_col = core._DD(x.hi.reshape(3, 1), x.lo.reshape(3, 1))
    z = core.add(x_col, y)
    assert z.hi.shape == (3, 4)
    x_full = core._DD(
        x.hi.reshape(3, 1).expand(3, 4).contiguous(),
        x.lo.reshape(3, 1).expand(3, 4).contiguous(),
    )
    y_full = core._DD(y.hi.expand(3, 4).contiguous(), y.lo.expand(3, 4).contiguous())
    z_full = core.add(x_full, y_full)
    assert (z.hi == z_full.hi).all() and (z.lo == z_full.lo).all()


def test_broadcast_scalar_operand(device):
    # A scalar (0-dim) DD broadcasts against a vector for both mul and add_d.
    gen = torch.Generator().manual_seed(28)
    v = rand_dd(5, gen, -50, 50, device)
    s = rand_dd(1, gen, -50, 50, device)
    scalar = core._DD(s.hi.reshape(()), s.lo.reshape(()))
    z = core.mul(v, scalar)
    assert z.hi.shape == (5,)
    refs = [a * b for a, b in zip(dd_to_mp(v), dd_to_mp(scalar) * 5)]
    assert_close_mp(z, refs, MUL_TOL)


# ---------------------------------------------------------------- conversions


def test_from_hilo_normalizes(device):
    # from_hilo must return a normalized pair (|lo| <= ulp(hi)/2) whose value
    # equals the exact sum hi + lo of the raw inputs.
    gen = torch.Generator().manual_seed(29)
    hi = rand_f64(N, gen, -50, 50).to(device)
    # A lo comparable in magnitude to hi: from_hilo must renormalize.
    lo = (hi * 0.3).to(device)
    x = core.from_hilo(hi, lo)
    refs = [mpf(h) + mpf(l) for h, l in zip(hi.cpu().tolist(), lo.cpu().tolist())]
    # Exact: two_sum loses nothing, so the DD value equals hi+lo bit-for-bit.
    vals = dd_to_mp(x)
    for v, r in zip(vals, refs):
        assert v == r
    # Normalized: |lo| <= ulp(hi)/2 for every element. With frexp giving
    # h = mant * 2**exp (mant in [0.5, 1)), ulp(h) = 2**(exp-53) and the
    # correctly-rounded two_sum guarantees |lo| <= ulp(h)/2 = 2**(exp-54).
    for h, l in zip(x.hi.cpu().tolist(), x.lo.cpu().tolist()):
        if h != 0.0 and math.isfinite(h):
            _, exp = math.frexp(h)
            assert abs(l) <= 2.0 ** (exp - 54)


def test_from_tensor_rejects_int():
    with pytest.raises(TypeError):
        core.from_tensor(torch.tensor([1, 2, 3]))


def test_from_tensor_rejects_bool():
    # 異常系: bool is not floating point either.
    with pytest.raises(TypeError):
        core.from_tensor(torch.tensor([True, False]))


def test_ops_reject_non_f64():
    f32 = torch.ones(2, dtype=torch.float32)
    with pytest.raises(TypeError):
        core.add(core._DD(f32, f32), core._DD(f32, f32))


def test_ops_reject_non_f64_all_binary():
    # 異常系: every core op guards its dtype; check the whole family.
    f32 = torch.ones(2, dtype=torch.float32)
    x = core._DD(f32, f32)
    for op in (core.add, core.sub, core.mul, core.div):
        with pytest.raises(TypeError):
            op(x, x)
    for op in (core.neg, core.abs, core.sqrt):
        with pytest.raises(TypeError):
            op(x)
    with pytest.raises(TypeError):
        core.add_d(x, f32)
    with pytest.raises(TypeError):
        core.mul_d(x, f32)


def test_from_tensor_upcasts_f32(device):
    t = torch.tensor([1.5, -0.25], dtype=torch.float32, device=device)
    x = core.from_tensor(t)
    assert x.hi.dtype == torch.float64 and (x.lo == 0).all()
    assert (
        x.hi == torch.tensor([1.5, -0.25], dtype=torch.float64, device=device)
    ).all()


def test_from_tensor_f64_is_exact_identity(device):
    # A float64 input must pass through with lo == 0 and hi bit-identical.
    t = torch.tensor(
        [math.pi, -1.0e300, 2.0**-1074], dtype=torch.float64, device=device
    )
    x = core.from_tensor(t)
    assert (x.hi == t).all() and (x.lo == 0).all()


def test_to_tensor_is_nearest_double(device):
    one = torch.ones(2, dtype=torch.float64, device=device)
    x = core.from_hilo(one, torch.full_like(one, 2.0**-60))
    assert (core.to_tensor(x) == 1.0).all()


def test_to_tensor_returns_hi(device):
    # For any normalized DD, to_tensor is exactly the hi word (nearest double).
    gen = torch.Generator().manual_seed(30)
    x = rand_dd(N, gen, -100, 100, device)
    assert (core.to_tensor(x) == x.hi).all()
