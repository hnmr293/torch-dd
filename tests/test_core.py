"""Accuracy tests for DD arithmetic against 256-bit mpmath references."""

import pytest
import torch
from mpmath import mpf

import torch_dd as dd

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
    assert_close_mp(dd.add(x, y), refs, ADD_TOL)


def test_add_cancellation(device):
    # y ~ -x with a perturbed lo part: the hi parts cancel exactly and the
    # result is ~2**-70 times smaller than the operands. The accurate add
    # must still meet its relative error bound.
    gen = torch.Generator().manual_seed(11)
    x = rand_dd(N, gen, -50, 50, device)
    y = dd.from_hilo(-x.hi, -x.lo + x.hi * 2.0**-70)
    refs = [a + b for a, b in zip(dd_to_mp(x), dd_to_mp(y))]
    assert_close_mp(dd.add(x, y), refs, ADD_TOL)


def test_sub_self_is_exact_zero(device):
    gen = torch.Generator().manual_seed(12)
    x = rand_dd(N, gen, -100, 100, device)
    z = dd.sub(x, x)
    assert (z.hi == 0).all() and (z.lo == 0).all()


def test_sub_small_tail(device):
    # (1 + 2**-60) - 1 must be exactly 2**-60: no bits may be lost.
    one = torch.ones(4, dtype=torch.float64, device=device)
    x = dd.from_hilo(one, torch.full_like(one, 2.0**-60))
    z = dd.sub(x, dd.from_tensor(one))
    assert (z.hi == 2.0**-60).all() and (z.lo == 0).all()


def test_add_d(device):
    gen = torch.Generator().manual_seed(13)
    x = rand_dd(N, gen, -100, 100, device)
    d = rand_f64(N, gen, -100, 100).to(device)
    refs = [a + mpf(b) for a, b in zip(dd_to_mp(x), d.cpu().tolist())]
    assert_close_mp(dd.add_d(x, d), refs, ADD_TOL)


def test_mul(device):
    gen = torch.Generator().manual_seed(14)
    x = rand_dd(N, gen, -100, 100, device)
    y = rand_dd(N, gen, -100, 100, device)
    refs = [a * b for a, b in zip(dd_to_mp(x), dd_to_mp(y))]
    assert_close_mp(dd.mul(x, y), refs, MUL_TOL)


def test_mul_d(device):
    gen = torch.Generator().manual_seed(15)
    x = rand_dd(N, gen, -100, 100, device)
    d = rand_f64(N, gen, -100, 100).to(device)
    refs = [a * mpf(b) for a, b in zip(dd_to_mp(x), d.cpu().tolist())]
    assert_close_mp(dd.mul_d(x, d), refs, MUL_TOL)


def test_div(device):
    gen = torch.Generator().manual_seed(16)
    x = rand_dd(N, gen, -100, 100, device)
    y = rand_dd(N, gen, -100, 100, device)
    refs = [a / b for a, b in zip(dd_to_mp(x), dd_to_mp(y))]
    assert_close_mp(dd.div(x, y), refs, DIV_TOL)


def test_div_mul_roundtrip(device):
    # Large-scale on-device consistency check without mpmath in the loop.
    gen = torch.Generator().manual_seed(17)
    n = 50_000
    x = rand_dd(n, gen, -100, 100, device)
    y = rand_dd(n, gen, -100, 100, device)
    w = dd.mul(dd.div(x, y), y)
    diff = dd.sub(w, x)
    rel = diff.hi.abs() / x.hi.abs()
    assert (rel <= 2.0**-98).all()


def test_neg_abs(device):
    gen = torch.Generator().manual_seed(18)
    x = rand_dd(N, gen, -100, 100, device)
    a = dd.abs(x)
    assert (a.hi >= 0).all()
    positive = x.hi >= 0
    assert dd.eq(a, x)[positive].all()
    assert dd.eq(a, dd.neg(x))[~positive].all()


def test_compare(device):
    gen = torch.Generator().manual_seed(19)
    x = rand_dd(N, gen, -100, 100, device)
    # delta is far above the DD ulp (~|x| * 2**-106), so y is strictly greater.
    delta = x.hi.abs() * 2.0**-80
    y = dd.add_d(x, delta)
    assert dd.lt(x, y).all() and dd.gt(y, x).all()
    assert dd.le(x, y).all() and dd.ge(y, x).all()
    assert dd.eq(x, x).all() and dd.le(x, x).all() and dd.ge(x, x).all()
    assert dd.ne(x, y).all() and (~dd.eq(x, y)).all()
    # Ordering must be decided by lo when the hi parts are equal.
    z = dd.DD(x.hi, x.lo - x.hi.abs() * 2.0**-60)
    assert dd.lt(z, x).all()


def test_broadcast(device):
    gen = torch.Generator().manual_seed(20)
    x = rand_dd(3, gen, -50, 50, device)
    y = rand_dd(4, gen, -50, 50, device)
    x_col = dd.DD(x.hi.reshape(3, 1), x.lo.reshape(3, 1))
    z = dd.add(x_col, y)
    assert z.hi.shape == (3, 4)
    x_full = dd.DD(
        x.hi.reshape(3, 1).expand(3, 4).contiguous(),
        x.lo.reshape(3, 1).expand(3, 4).contiguous(),
    )
    y_full = dd.DD(y.hi.expand(3, 4).contiguous(), y.lo.expand(3, 4).contiguous())
    z_full = dd.add(x_full, y_full)
    assert (z.hi == z_full.hi).all() and (z.lo == z_full.lo).all()


def test_from_tensor_rejects_int():
    with pytest.raises(TypeError):
        dd.from_tensor(torch.tensor([1, 2, 3]))


def test_ops_reject_non_f64():
    f32 = torch.ones(2, dtype=torch.float32)
    with pytest.raises(TypeError):
        dd.add(dd.DD(f32, f32), dd.DD(f32, f32))


def test_from_tensor_upcasts_f32(device):
    t = torch.tensor([1.5, -0.25], dtype=torch.float32, device=device)
    x = dd.from_tensor(t)
    assert x.hi.dtype == torch.float64 and (x.lo == 0).all()
    assert (x.hi == torch.tensor([1.5, -0.25], dtype=torch.float64, device=device)).all()


def test_to_tensor_is_nearest_double(device):
    one = torch.ones(2, dtype=torch.float64, device=device)
    x = dd.from_hilo(one, torch.full_like(one, 2.0**-60))
    assert (dd.to_tensor(x) == 1.0).all()
