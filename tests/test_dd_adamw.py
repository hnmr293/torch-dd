"""Tests for the double-double AdamW optimizers in examples/ (both the
DDTensor-based dd_adamw and the functional dd_adamw_native).

Two guarantees: the DD update reproduces the exact AdamW formula (checked
against an mpmath reference far below float64 resolution), and the optimizer
actually drives a small problem to its minimum.
"""

import os
import sys

import mpmath
import pytest
import torch

from torch_dd import DDTensor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "examples"))
from dd_adamw import DDAdamW  # noqa: E402
from dd_adamw_native import DDAdamW as DDAdamWNative  # noqa: E402

mpmath.mp.prec = 200


@pytest.fixture(params=[DDAdamW, DDAdamWNative], ids=["ddtensor", "native"])
def optim_cls(request):
    return request.param


def _mpf_adamw_reference(theta0, grads, lr, b1, b2, eps, wd):
    """AdamW in 200-bit mpmath, mirroring the *float64* hyper-parameter
    constants the DD optimizer actually uses (so the two agree in the limit
    of exact arithmetic, differing only by the DD op error ~2**-105)."""
    m = mpmath.mpf(0)
    v = mpmath.mpf(0)
    th = mpmath.mpf(theta0)
    for t, g in enumerate(grads, 1):
        gm = mpmath.mpf(g)
        m = mpmath.mpf(b1) * m + mpmath.mpf(1.0 - b1) * gm
        v = mpmath.mpf(b2) * v + mpmath.mpf(1.0 - b2) * gm * gm
        m_hat = m / mpmath.mpf(1.0 - b1**t)
        v_hat = v / mpmath.mpf(1.0 - b2**t)
        update = m_hat / (mpmath.sqrt(v_hat) + mpmath.mpf(eps))
        th = th - mpmath.mpf(lr) * (update + mpmath.mpf(wd) * th)
    return th


def test_ddadamw_matches_mpmath(device, optim_cls):
    lr, b1, b2, eps, wd = 0.01, 0.9, 0.999, 1e-8, 0.01
    theta0 = 0.5
    grads = [0.3, -0.2, 0.1, 0.4, -0.5, 0.25, -0.15, 0.05, -0.35, 0.12]
    p = DDTensor(
        torch.full((1,), theta0, dtype=torch.float64, device=device),
        torch.zeros(1, dtype=torch.float64, device=device),
        requires_grad=True,
    )
    opt = optim_cls([p], lr=lr, betas=(b1, b2), eps=eps, weight_decay=wd)
    for g in grads:
        p.grad = DDTensor(
            torch.full((1,), g, dtype=torch.float64, device=device),
            torch.zeros(1, dtype=torch.float64, device=device),
        )
        opt.step()
    got = mpmath.mpf(p.hi.item()) + mpmath.mpf(p.lo.item())
    ref = _mpf_adamw_reference(theta0, grads, lr, b1, b2, eps, wd)
    assert abs(float((got - ref) / ref)) <= 2.0**-90


def test_ddadamw_beats_float64_drift(device, optim_cls):
    # A tiny (1 - beta) mixes a large running mean with a tiny increment every
    # step; in float64 the increment is lost to rounding, in DD it is kept.
    # After many steps the DD state stays exact where a plain f64 update drifts.
    lr, b1, b2, eps, wd = 0.0, 1.0 - 2.0**-30, 1.0 - 2.0**-30, 1e-12, 0.0
    grads = [1.0] * 200
    p = DDTensor(
        torch.zeros(1, dtype=torch.float64, device=device),
        torch.zeros(1, dtype=torch.float64, device=device),
        requires_grad=True,
    )
    opt = optim_cls([p], lr=lr, betas=(b1, b2), eps=eps, weight_decay=wd)
    for g in grads:
        p.grad = DDTensor(
            torch.full((1,), g, dtype=torch.float64, device=device),
            torch.zeros(1, dtype=torch.float64, device=device),
        )
        opt.step()
    # lr = 0 leaves theta unchanged; the point is that m/v accumulate exactly.
    m_val = mpmath.mpf(opt._m[0].hi.item()) + mpmath.mpf(opt._m[0].lo.item())
    beta1 = mpmath.mpf(b1)
    ref_m = (1 - beta1) * sum(beta1 ** (200 - 1 - k) for k in range(200))
    assert abs(float((m_val - ref_m) / ref_m)) <= 2.0**-95


def test_ddadamw_minimizes_quadratic(device, optim_cls):
    # Recover a target vector by minimizing 0.5 * ||x - target||^2.
    torch.manual_seed(0)
    target = torch.randn(16, dtype=torch.float64, device=device)
    hi = torch.zeros(16, dtype=torch.float64, device=device)
    x = DDTensor(hi.clone(), torch.zeros_like(hi), requires_grad=True)
    tgt = DDTensor(target, torch.zeros_like(target))
    opt = optim_cls([x], lr=0.1, weight_decay=0.0)
    for _ in range(400):
        opt.zero_grad()
        diff = x - tgt
        loss = (diff * diff).sum()
        loss.backward()
        opt.step()
    assert (x.hi - target).abs().max().item() < 1e-4
