"""Tests for the tensor-creation factories (torch_dd.zeros/ones/tensor/...).

Covers 正常系 (shapes, values, dtype, device, requires_grad), the double-double
accuracy of arange/linspace/logspace, 異常系 (non-float data, negative steps),
and 境界値 (empty, singleton, scalar, endpoints).
"""

import mpmath
import numpy as np
import pytest
import torch

import torch_dd as dd
from torch_dd import DDTensor

from helpers import dd_to_mp

mpmath.mp.prec = 200


def _is_f64_dd(x):
    return (
        isinstance(x, DDTensor)
        and x.hi.dtype == torch.float64
        and x.lo.dtype == torch.float64
    )


# --------------------------------------------------------------- 正常系: shapes


def test_shape_filled_factories(device):
    z = dd.zeros(2, 3, device=device)
    o = dd.ones(2, 3, device=device)
    f = dd.full((2, 3), 1.5, device=device)
    assert _is_f64_dd(z) and z.hi.shape == (2, 3)
    assert (z.hi == 0).all() and (z.lo == 0).all()
    assert (o.hi == 1).all() and (o.lo == 0).all()
    assert (f.hi == 1.5).all() and (f.lo == 0).all()
    # empty: only shape and lo are defined (hi is uninitialised)
    e = dd.empty(2, 3, device=device)
    assert _is_f64_dd(e) and e.hi.shape == (2, 3) and (e.lo == 0).all()
    assert z.hi.device.type == torch.device(device).type


def test_eye(device):
    i = dd.eye(3, device=device)
    assert torch.equal(i.hi, torch.eye(3, dtype=torch.float64, device=device))
    assert (i.lo == 0).all()
    r = dd.eye(2, 3, device=device)
    assert torch.equal(r.hi, torch.eye(2, 3, dtype=torch.float64, device=device))


def test_tensor_and_as_tensor(device):
    t = dd.tensor([1.5, 2.5], device=device)
    assert _is_f64_dd(t) and t.hi.tolist() == [1.5, 2.5] and (t.lo == 0).all()
    # from a DDTensor -> an independent clone
    c = dd.tensor(t)
    c.hi[0] = 9.0
    assert t.hi[0].item() == 1.5
    # as_tensor of a DDTensor is identity
    assert dd.as_tensor(t) is t
    a = dd.as_tensor([3.0, 4.0], device=device)
    assert _is_f64_dd(a) and a.hi.tolist() == [3.0, 4.0]


def test_like_factories(device):
    src = dd.tensor([[1.0, 2.0], [3.0, 4.0]], device=device)
    assert (dd.zeros_like(src).hi == 0).all()
    assert (dd.ones_like(src).hi == 1).all()
    fl = dd.full_like(src, 7.0)
    assert (fl.hi == 7.0).all() and (fl.lo == 0).all()
    el = dd.empty_like(src)
    assert el.hi.shape == src.hi.shape and (el.lo == 0).all()
    assert dd.zeros_like(src).hi.device == src.hi.device


def test_random_factories(device):
    g1 = torch.Generator(device=device)
    g1.manual_seed(0)
    g2 = torch.Generator(device=device)
    g2.manual_seed(0)
    r1 = dd.rand(4, generator=g1, device=device)
    r2 = dd.rand(4, generator=g2, device=device)
    assert _is_f64_dd(r1) and torch.equal(r1.hi, r2.hi)  # reproducible
    assert ((r1.hi >= 0) & (r1.hi < 1)).all() and (r1.lo == 0).all()
    n = dd.randn(100, generator=g1, device=device)
    assert _is_f64_dd(n) and (n.lo == 0).all()
    assert dd.rand_like(r1).hi.shape == (4,)
    assert dd.randn_like(r1).hi.shape == (4,)
    # normal with std = 0 is deterministic at the mean
    d = dd.normal(5.0, 0.0, (3,), device=device)
    assert (d.hi == 5.0).all() and (d.lo == 0).all()


def test_requires_grad(device):
    x = dd.ones(3, requires_grad=True, device=device)
    assert x.requires_grad
    x.sum().backward()
    assert isinstance(x.grad, DDTensor) and (x.grad.hi == 1).all()


# ------------------------------------------------------- 正常系: DD accuracy


def test_arange_matches_and_dd_precise(device):
    a = dd.arange(0, 10, 2, device=device)
    assert torch.equal(a.hi, torch.arange(0, 10, 2, dtype=torch.float64, device=device))
    assert (a.lo == 0).all()
    # fractional step: element k is exactly k * float64(step) in double-double
    step = 0.1
    frac = dd.arange(0.0, 1.0, step, device=device)
    assert frac.hi.numel() == torch.arange(0.0, 1.0, step).numel()
    for k, v in enumerate(dd_to_mp(frac)):
        assert abs(v - k * mpmath.mpf(step)) <= 2.0**-100


def test_linspace_dd_precision(device):
    steps = 7
    L = dd.linspace(0.0, 1.0, steps, device=device)
    assert L.hi[0].item() == 0.0 and L.hi[-1].item() == 1.0  # endpoints exact
    torch.testing.assert_close(
        L.hi,
        torch.linspace(0, 1, steps, dtype=torch.float64, device=device),
        rtol=0,
        atol=1e-12,
    )
    refs = [mpmath.mpf(k) / (steps - 1) for k in range(steps)]
    dd_err = max(abs(v - r) for v, r in zip(dd_to_mp(L), refs))
    tl = torch.linspace(0, 1, steps, dtype=torch.float64)
    f64_err = max(abs(mpmath.mpf(tl[k].item()) - refs[k]) for k in range(steps))
    assert dd_err <= 2.0**-100
    assert dd_err < f64_err  # DD is strictly more accurate than float64


def test_logspace_dd_precision(device):
    steps = 5
    Lg = dd.logspace(0.0, 4.0, steps, base=10.0, device=device)
    refs = [mpmath.mpf(10) ** (mpmath.mpf(4 * k) / (steps - 1)) for k in range(steps)]
    rel = max(abs((v - r) / r) for v, r in zip(dd_to_mp(Lg), refs))
    assert rel <= 2.0**-95


# ---------------------------------------------------------------- 異常系


def test_non_float_data_rejected(device):
    with pytest.raises(TypeError):
        dd.tensor(torch.tensor([1, 2, 3]))
    with pytest.raises(TypeError):
        dd.as_tensor([1, 2, 3])


def test_linspace_negative_steps(device):
    with pytest.raises(ValueError):
        dd.linspace(0.0, 1.0, -1, device=device)


# ---------------------------------------------------------------- 境界値


def test_empty_and_singleton(device):
    assert dd.zeros(0, device=device).hi.numel() == 0
    assert dd.linspace(0.0, 1.0, 0, device=device).hi.numel() == 0
    one = dd.linspace(2.0, 5.0, 1, device=device)
    assert one.hi.tolist() == [2.0] and (one.lo == 0).all()  # single point = start
    assert dd.arange(1.0, 1.0, device=device).hi.numel() == 0


def test_scalar(device):
    s = dd.tensor(3.0, device=device)
    assert s.hi.ndim == 0 and s.hi.item() == 3.0 and s.lo.item() == 0.0
    f = dd.full((), 2.5, device=device)
    assert f.hi.ndim == 0 and f.hi.item() == 2.5


def test_from_numpy():
    t = dd.from_numpy(np.array([1.5, 2.5, 3.5]))
    assert isinstance(t, DDTensor)
    assert t.hi.tolist() == [1.5, 2.5, 3.5] and (t.lo == 0).all()
    ti = dd.from_numpy(np.array([1, 2, 3]))  # integer array converts losslessly
    assert ti.hi.tolist() == [1.0, 2.0, 3.0]


def test_ddtensor_name_removed():
    assert not hasattr(dd, "ddtensor")
    assert hasattr(dd, "tensor")
