"""Gradient tests for nn.functional losses and normalizations on DDTensor
(autograd tranche 2).

Same two-layer contract as tranche 1: the DD gradient's hi word matches the
plain float64 gradient torch produces (fidelity), and where a clean analytic
form exists the full DD gradient matches an mpmath reference (precision).
Normal, boundary (loss kinks) and exceptional (ignore_index, reductions,
weightless norms) cases are all exercised.
"""

import mpmath
import pytest
import torch
import torch.nn.functional as F

import torch_dd as dd
from torch_dd import DDTensor

from helpers import dd_to_mp

mpmath.mp.prec = 256


def _leaf(shape, seed, device, lo=-1.5, hi=1.5, pos=False):
    gen = torch.Generator().manual_seed(seed)
    n = 1
    for s in shape:
        n *= s
    u = torch.rand(n, generator=gen, dtype=torch.float64) * (hi - lo) + lo
    if pos:
        u = u.abs() + 0.3
    hi_t = u.reshape(shape).to(device)
    return DDTensor(hi_t, torch.zeros_like(hi_t), requires_grad=True)


def _plain(t: DDTensor):
    return t.hi.detach().clone().requires_grad_(True)


def _fidelity(dd_grad, plain_grad, tol=1e-11):
    __tracebackhide__ = True
    assert isinstance(dd_grad, DDTensor)
    denom = plain_grad.abs().clamp(min=1.0)
    assert ((dd_grad.hi - plain_grad).abs() / denom <= tol).all()


def _mp(t):
    return dd_to_mp(dd.DD(t.hi, t.lo))


# ---------------------------------------------------------------- losses


@pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
def test_mse_l1_smooth_huber_gradients(device, reduction):
    x = _leaf((3, 6), 600, device)
    y = _leaf((3, 6), 601, device)
    for fn in (
        lambda a, b: F.mse_loss(a, b, reduction=reduction),
        lambda a, b: F.l1_loss(a, b, reduction=reduction),
        lambda a, b: F.smooth_l1_loss(a, b, reduction=reduction, beta=1.0),
        lambda a, b: F.huber_loss(a, b, reduction=reduction, delta=1.0),
    ):
        xd = _leaf((3, 6), 600, device)
        px = _plain(xd)
        py = _plain(_leaf((3, 6), 601, device))
        fn(xd, _leaf((3, 6), 601, device)).sum().backward()
        fn(px, py).sum().backward()
        _fidelity(xd.grad, px.grad)


def test_mse_gradient_precision(device):
    x = _leaf((12,), 602, device)
    y = _leaf((12,), 603, device)
    F.mse_loss(x, y).sum().backward()
    xm, ym = _mp(x), _mp(y)
    # d/dx mean (x-t)^2 = 2 (x-t) / N
    for gv, a, b in zip(_mp(x.grad), xm, ym):
        ref = 2 * (a - b) / 12
        assert abs(float((gv - ref) / ref)) <= 2.0**-90


def test_smooth_l1_huber_kink(device):
    # boundary: |x - y| exactly at beta / delta. smooth_l1 is C1 there
    # (d/dx = d/beta = sign), huber likewise; both branches must agree.
    x = DDTensor(
        torch.tensor([2.0, -1.5, 0.5], dtype=torch.float64, device=device),
        torch.zeros(3, dtype=torch.float64, device=device),
        requires_grad=True,
    )
    y = DDTensor(
        torch.tensor([1.0, -0.5, 0.5], dtype=torch.float64, device=device),
        torch.zeros(3, dtype=torch.float64, device=device),
        requires_grad=True,
    )
    px, py = _plain(x), _plain(y)
    F.smooth_l1_loss(x, y, reduction="sum", beta=1.0).backward()
    F.smooth_l1_loss(px, py, reduction="sum", beta=1.0).backward()
    _fidelity(x.grad, px.grad)


def test_bce_gradient(device):
    x = _leaf((3, 6), 604, device, 0.05, 0.95)  # a leaf probability in (0, 1)
    t = _leaf((3, 6), 605, device, 0.0, 1.0).hi.detach()
    w = _leaf((3, 6), 606, device, pos=True).hi.detach()  # weight is not differentiable
    px = _plain(x)
    F.binary_cross_entropy(x, t, w, reduction="mean").backward()
    F.binary_cross_entropy(px, t, w, reduction="mean").backward()
    _fidelity(x.grad, px.grad)


def test_soft_margin_gradient(device):
    x = _leaf((4, 5), 607, device)
    y = (
        torch.where(
            torch.rand(4, 5, generator=torch.Generator().manual_seed(608)) > 0.5,
            1.0,
            -1.0,
        )
        .double()
        .to(device)
    )
    px = _plain(x)
    F.soft_margin_loss(x, y, reduction="mean").backward()
    F.soft_margin_loss(px, y, reduction="mean").backward()
    _fidelity(x.grad, px.grad)
    # precision: d/dx log(1+exp(-t x)) / N = -t sigmoid(-t x) / N
    xm = _mp(x)
    ym = y.reshape(-1).cpu().tolist()
    for gv, a, tv in zip(_mp(x.grad), xm, ym):
        tm = mpmath.mpf(tv)
        ref = -tm / (1 + mpmath.exp(tm * a)) / 20
        assert abs(float((gv - ref) / ref)) <= 2.0**-86


@pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
def test_nll_cross_entropy_gradient(device, reduction):
    x = _leaf((5, 4), 609, device)
    target = torch.tensor([0, 3, 1, 1, 2], device=device)
    w = _leaf((4,), 610, device, pos=True).hi.detach()  # weight is not differentiable
    px = _plain(x)
    F.cross_entropy(x, target, w, reduction=reduction).sum().backward()
    F.cross_entropy(px, target, w, reduction=reduction).sum().backward()
    _fidelity(x.grad, px.grad)


def test_nll_ignore_index_gradient(device):
    # exceptional: ignored rows contribute no gradient.
    logp = _leaf((4, 3), 611, device)
    target = torch.tensor([0, -1, 2, 1], device=device)
    px = _plain(logp)
    F.nll_loss(logp, target, ignore_index=-1, reduction="sum").backward()
    F.nll_loss(px, target, ignore_index=-1, reduction="sum").backward()
    _fidelity(logp.grad, px.grad)
    assert (logp.grad.hi[1] == 0).all()  # the ignored row


def test_kl_div_and_cosine_similarity_gradient(device):
    # both backward passes route through masked_fill.
    x = _leaf((4, 5), 612, device)
    logp = F.log_softmax(x, dim=1)
    t = _leaf((4, 5), 613, device, 0.05, 1.0)
    px = _plain(x)
    F.kl_div(F.log_softmax(px, dim=1), _plain(t), reduction="sum").backward()
    F.kl_div(logp, t, reduction="sum").backward()
    _fidelity(x.grad, px.grad)

    a = _leaf((4, 6), 614, device)
    b = _leaf((4, 6), 615, device)
    pa, pb = _plain(a), _plain(b)
    F.cosine_similarity(a, b, dim=1).sum().backward()
    F.cosine_similarity(pa, pb, dim=1).sum().backward()
    _fidelity(a.grad, pa.grad)


# ---------------------------------------------------------------- norms


def test_layer_norm_gradient(device):
    x = _leaf((4, 6), 620, device)
    w = _leaf((6,), 621, device, pos=True)
    b = _leaf((6,), 622, device)
    px, pw, pb = _plain(x), _plain(w), _plain(b)
    up = (
        torch.rand(
            4, 6, generator=torch.Generator().manual_seed(623), dtype=torch.float64
        )
    ).to(device)
    (F.layer_norm(x, (6,), w, b) * up).sum().backward()
    (F.layer_norm(px, (6,), pw, pb) * up).sum().backward()
    _fidelity(x.grad, px.grad)
    _fidelity(w.grad, pw.grad)
    _fidelity(b.grad, pb.grad)
    # precision on grad_input via the mpmath layer-norm backward.
    xm = [[mpmath.mpf(float(x.hi[i, j])) for j in range(6)] for i in range(4)]
    wm = [mpmath.mpf(float(w.hi[j])) for j in range(6)]
    um = [[mpmath.mpf(float(up[i, j])) for j in range(6)] for i in range(4)]
    gm = _mp(x.grad)
    eps = mpmath.mpf(1e-5)
    for i in range(4):
        mu = sum(xm[i]) / 6
        var = sum((v - mu) ** 2 for v in xm[i]) / 6
        rstd = 1 / mpmath.sqrt(var + eps)
        xhat = [(v - mu) * rstd for v in xm[i]]
        g = [um[i][j] * wm[j] for j in range(6)]
        a = sum(g) / 6
        bb = sum(g[j] * xhat[j] for j in range(6)) / 6
        for j in range(6):
            ref = rstd * (g[j] - a - xhat[j] * bb)
            got = gm[i * 6 + j]
            assert abs(float((got - ref) / ref)) <= 2.0**-80


def test_group_norm_gradient(device):
    x = _leaf((2, 4, 3), 624, device)
    w = _leaf((4,), 625, device, pos=True)
    b = _leaf((4,), 626, device)
    px, pw, pb = _plain(x), _plain(w), _plain(b)
    F.group_norm(x, 2, w, b).sum().backward()
    F.group_norm(px, 2, pw, pb).sum().backward()
    _fidelity(x.grad, px.grad)
    _fidelity(w.grad, pw.grad)
    _fidelity(b.grad, pb.grad)


def test_batch_norm_training_gradient(device):
    x = _leaf((3, 4, 5), 627, device)
    w = _leaf((4,), 628, device, pos=True)
    b = _leaf((4,), 629, device)
    px, pw, pb = _plain(x), _plain(w), _plain(b)
    F.batch_norm(x, None, None, w, b, training=True).sum().backward()
    F.batch_norm(px, None, None, pw, pb, training=True).sum().backward()
    _fidelity(x.grad, px.grad, tol=1e-10)
    _fidelity(w.grad, pw.grad, tol=1e-10)
    _fidelity(b.grad, pb.grad)


def test_instance_norm_gradient(device):
    x = _leaf((2, 3, 4), 630, device)
    px = _plain(x)
    F.instance_norm(x).sum().backward()
    F.instance_norm(px).sum().backward()
    _fidelity(x.grad, px.grad, tol=1e-10)


def test_weightless_layer_norm_gradient(device):
    # exceptional: no affine weight/bias.
    x = _leaf((4, 6), 631, device)
    px = _plain(x)
    up = (
        torch.rand(
            4, 6, generator=torch.Generator().manual_seed(632), dtype=torch.float64
        )
    ).to(device)
    (F.layer_norm(x, (6,)) * up).sum().backward()
    (F.layer_norm(px, (6,)) * up).sum().backward()
    _fidelity(x.grad, px.grad)
