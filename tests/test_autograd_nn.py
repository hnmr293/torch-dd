"""Gradient tests for nn.functional ops on DDTensor (autograd for the 4b set).

Autograd records the standard aten derivative formulas above
__torch_dispatch__; the backward pass replays those *_backward ops in DD
arithmetic. Each op is checked two ways:

- fidelity: the DD gradient's hi word matches the plain float64 gradient
  torch produces from the same op (structural correctness), and
- precision: the full DD gradient matches an independent mpmath analytic
  derivative far below float64 resolution.

This file is tranche 1: the elementwise activations, softmax family, glu
and prelu. Normal (interior points), boundary (kinks / saturation) and
exceptional (reused leaves, broadcasting, extreme inputs) cases are all
exercised.
"""

import math

import mpmath
import pytest
import torch
import torch.nn.functional as F

import torch_dd as dd
from torch_dd import DDTensor

from helpers import dd_to_mp

mpmath.mp.prec = 256

# float64 formula constants torch bakes into the backward kernels; the
# mpmath references mirror them so the analytic derivative is the one torch
# actually differentiates, not an idealized real.
_SELU_ALPHA = 1.6732632423543772
_SELU_SCALE = 1.0507009873554805
_M_SQRT1_2 = 0.7071067811865476
_M_2_SQRTPI = 1.1283791670955126
_GELU_BETA = 0.7978845608028654  # sqrt(2/pi)
_GELU_KAPPA = 0.044715


def _leaf(vals, device):
    hi = torch.tensor(vals, dtype=torch.float64, device=device)
    return DDTensor(hi, torch.zeros_like(hi), requires_grad=True)


def _dd_grad(fn, x):
    fn(x).sum().backward()
    return x.grad


def _torch_grad(fn, vals, device):
    t = torch.tensor(vals, dtype=torch.float64, device=device, requires_grad=True)
    fn(t).sum().backward()
    return t.grad


def _sig(v):
    return 1 / (1 + mpmath.exp(-v))


def _softplus(v):
    return mpmath.log(1 + mpmath.exp(v))


# name -> (forward fn, mpmath derivative). The forward fn is applied to both a
# DDTensor and a plain tensor, so it must not close over dtype.
_ACTS = {
    "relu": (F.relu, lambda v: mpmath.mpf(1) if v > 0 else mpmath.mpf(0)),
    "leaky_relu": (
        lambda t: F.leaky_relu(t, 0.1),
        lambda v: mpmath.mpf(1) if v > 0 else mpmath.mpf(0.1),
    ),
    "elu": (
        lambda t: F.elu(t, alpha=1.3),
        lambda v: mpmath.mpf(1) if v > 0 else mpmath.mpf(1.3) * mpmath.exp(v),
    ),
    "celu": (
        lambda t: F.celu(t, alpha=1.3),
        lambda v: mpmath.mpf(1) if v > 0 else mpmath.exp(v / mpmath.mpf(1.3)),
    ),
    "selu": (
        F.selu,
        lambda v: mpmath.mpf(_SELU_SCALE)
        * (mpmath.mpf(1) if v > 0 else mpmath.mpf(_SELU_ALPHA) * mpmath.exp(v)),
    ),
    "gelu": (
        F.gelu,
        lambda v: mpmath.mpf(0.5) * (1 + mpmath.erf(v * mpmath.mpf(_M_SQRT1_2)))
        + v
        * mpmath.mpf(_M_2_SQRTPI)
        * mpmath.mpf(_M_SQRT1_2)
        * mpmath.mpf(0.5)
        * mpmath.exp(-mpmath.mpf(0.5) * v * v),
    ),
    "gelu_tanh": (
        lambda t: F.gelu(t, approximate="tanh"),
        None,  # filled below (needs a helper)
    ),
    "silu": (F.silu, lambda v: _sig(v) * (1 + v * (1 - _sig(v)))),
    "mish": (
        F.mish,
        lambda v: mpmath.tanh(_softplus(v))
        + v * _sig(v) * (1 - mpmath.tanh(_softplus(v)) ** 2),
    ),
    "softplus": (F.softplus, lambda v: _sig(v)),
    "hardtanh": (
        F.hardtanh,
        lambda v: mpmath.mpf(1) if -1 < v < 1 else mpmath.mpf(0),
    ),
    "hardshrink": (
        F.hardshrink,
        lambda v: mpmath.mpf(1) if abs(v) > 0.5 else mpmath.mpf(0),
    ),
    "softshrink": (
        F.softshrink,
        lambda v: mpmath.mpf(1) if abs(v) > 0.5 else mpmath.mpf(0),
    ),
    "hardsigmoid": (
        F.hardsigmoid,
        lambda v: mpmath.mpf(1) / 6 if -3 < v < 3 else mpmath.mpf(0),
    ),
    "hardswish": (
        F.hardswish,
        lambda v: (
            mpmath.mpf(0)
            if v <= -3
            else (mpmath.mpf(1) if v >= 3 else (2 * v + 3) / mpmath.mpf(6))
        ),
    ),
    "sigmoid": (torch.sigmoid, lambda v: _sig(v) * (1 - _sig(v))),
    "logsigmoid": (F.logsigmoid, lambda v: _sig(-v)),
}


def _d_gelu_tanh(v):
    kB, kK = mpmath.mpf(_GELU_BETA), mpmath.mpf(_GELU_KAPPA)
    inner = kB * (v + kK * v**3)
    t = mpmath.tanh(inner)
    left_d = mpmath.mpf(0.5) * (1 + t)
    right_d = mpmath.mpf(0.5) * v * (1 - t * t) * kB * (1 + 3 * kK * v * v)
    return left_d + right_d


_ACTS["gelu_tanh"] = (_ACTS["gelu_tanh"][0], _d_gelu_tanh)

# Interior points, one comfortably inside every branch of every activation
# and never on a kink (kinks at 0, +-0.5, +-1, +-3 are all avoided).
_INTERIOR = [-4.3, -2.1, -1.4, -0.7, -0.2, 0.3, 0.8, 1.6, 2.7, 4.1]


# Two activations expose reduced precision in torch's OWN backward kernel,
# not in ours:
#   - hardsigmoid multiplies the gradient by a float32 1/6 (~0.16666667), so
#     torch's float64 gradient is only ~f32-accurate; our DD gradient is the
#     correct 1/6, so it is checked against mpmath, not against torch.
#   - celu's autograd passes elu_backward a reduced-precision 1/alpha
#     input_scale (off by ~3e-8 from the exact reciprocal), so the DD gradient
#     faithfully reproduces torch (fidelity holds exactly) but cannot match the
#     ideal analytic derivative; only fidelity is checked for it.
_SKIP_FIDELITY = {"hardsigmoid"}
_SKIP_IDEAL = {"celu"}


@pytest.mark.parametrize("name", sorted(_ACTS))
def test_activation_gradient(device, name):
    fn, deriv = _ACTS[name]
    x = _leaf(_INTERIOR, device)
    grad = _dd_grad(fn, x)
    assert isinstance(grad, DDTensor)
    if name not in _SKIP_FIDELITY:
        # fidelity: hi matches torch's own float64 gradient.
        ref = _torch_grad(fn, _INTERIOR, device)
        assert (grad.hi - ref).abs().max().item() <= 1e-12
    if name not in _SKIP_IDEAL:
        # precision: full DD gradient matches the mpmath analytic derivative.
        vals = dd_to_mp(dd.DD(grad.hi, grad.lo))
        for v, gv in zip(_INTERIOR, vals):
            ref_d = deriv(mpmath.mpf(v))
            if ref_d == 0:
                assert gv == 0
            else:
                assert abs(float((gv - ref_d) / ref_d)) <= 2.0**-88


# ---------------------------------------------------------------- boundary


def test_activation_kinks_match_torch(device):
    # At a kink torch picks a branch by a fixed comparison; the DD gradient
    # must resolve it identically. Compare the hi word to torch's own
    # gradient exactly at each kink.
    cases = {
        "relu": (F.relu, [0.0]),
        "hardtanh": (F.hardtanh, [-1.0, 1.0]),
        "hardshrink": (F.hardshrink, [-0.5, 0.5]),
        "softshrink": (F.softshrink, [-0.5, 0.5]),
        "hardsigmoid": (F.hardsigmoid, [-3.0, 3.0]),
        "hardswish": (F.hardswish, [-3.0, 3.0]),
        "leaky_relu": (lambda t: F.leaky_relu(t, 0.1), [0.0]),
    }
    for name, (fn, pts) in cases.items():
        x = _leaf(pts, device)
        grad = _dd_grad(fn, x)
        ref = _torch_grad(fn, pts, device)
        assert (grad.hi == ref).all(), (name, grad.hi.tolist(), ref.tolist())
        assert (grad.lo == 0).all(), name


def test_saturation_is_finite_and_exact(device):
    # softplus saturates to the identity (grad -> 1) and sigmoid saturates
    # to 0 far from the origin; both must stay finite (no exp overflow to
    # nan) and hit the exact saturated value.
    big = [-120.0, -60.0, 60.0, 120.0]
    gsp = _dd_grad(F.softplus, _leaf(big, device))
    assert torch.isfinite(gsp.hi).all()
    # softplus'(x) = sigmoid(x): ~0 for very negative, ~1 for very positive.
    assert gsp.hi[0].item() < 1e-20 and abs(gsp.hi[3].item() - 1.0) < 1e-20
    gsig = _dd_grad(torch.sigmoid, _leaf(big, device))
    assert torch.isfinite(gsig.hi).all()
    assert (gsig.hi.abs() < 1e-20).all()


# ---------------------------------------------------------------- exceptional


def test_reused_leaf_accumulates(device):
    # relu(x) + sigmoid(x): the leaf gradient accumulates both branches.
    x = _leaf(_INTERIOR, device)
    (F.relu(x) + torch.sigmoid(x)).sum().backward()
    vals = dd_to_mp(dd.DD(x.grad.hi, x.grad.lo))
    for v, gv in zip(_INTERIOR, vals):
        vm = mpmath.mpf(v)
        ref = (mpmath.mpf(1) if v > 0 else mpmath.mpf(0)) + _sig(vm) * (1 - _sig(vm))
        assert abs(float((gv - ref) / ref)) <= 2.0**-88


def test_gradient_through_higher_dims(device):
    # A 3-D input keeps the elementwise gradient correct under a non-trivial
    # upstream (weighted sum), exercising broadcasting in the backward.
    gen = torch.Generator().manual_seed(500)
    hi = (torch.rand(2, 3, 4, generator=gen, dtype=torch.float64) * 6 - 3).to(device)
    x = DDTensor(hi, torch.zeros_like(hi), requires_grad=True)
    w = (torch.rand(2, 3, 4, generator=gen, dtype=torch.float64)).to(device)
    (F.silu(x) * w).sum().backward()
    ref_x = hi.clone().requires_grad_(True)
    (F.silu(ref_x) * w).sum().backward()
    assert (x.grad.hi - ref_x.grad).abs().max().item() <= 1e-12


# ---------------------------------------------------------------- softmax


@pytest.mark.parametrize("fn_name", ["softmax", "log_softmax"])
def test_softmax_family_gradient(device, fn_name):
    gen = torch.Generator().manual_seed(501)
    hi = (torch.rand(4, 5, generator=gen, dtype=torch.float64) * 8 - 4).to(device)
    # A non-uniform upstream so the gradient is not identically zero.
    up = (torch.rand(4, 5, generator=gen, dtype=torch.float64) + 0.1).to(device)
    fn = F.softmax if fn_name == "softmax" else F.log_softmax

    x = DDTensor(hi, torch.zeros_like(hi), requires_grad=True)
    (fn(x, dim=1) * up).sum().backward()
    ref_x = hi.clone().requires_grad_(True)
    (fn(ref_x, dim=1) * up).sum().backward()
    assert (x.grad.hi - ref_x.grad).abs().max().item() <= 1e-12

    # Precision: analytic Jacobian-vector product in mpmath.
    xm = [[mpmath.mpf(float(hi[i, j])) for j in range(5)] for i in range(4)]
    um = [[mpmath.mpf(float(up[i, j])) for j in range(5)] for i in range(4)]
    gm = dd_to_mp(dd.DD(x.grad.hi, x.grad.lo))
    for i in range(4):
        m = max(xm[i])
        es = [mpmath.exp(v - m) for v in xm[i]]
        s = sum(es, mpmath.mpf(0))
        p = [e / s for e in es]  # softmax row
        for j in range(5):
            if fn_name == "softmax":
                # d/dx_j sum_k u_k p_k = p_j (u_j - sum_k u_k p_k)
                dot = sum(um[i][k] * p[k] for k in range(5))
                ref = p[j] * (um[i][j] - dot)
            else:
                # log_softmax: d/dx_j sum_k u_k logp_k = u_j - p_j sum_k u_k
                usum = sum(um[i])
                ref = um[i][j] - p[j] * usum
            got = gm[i * 5 + j]
            denom = abs(ref) if ref != 0 else mpmath.mpf(1)
            assert abs(float((got - ref) / denom)) <= 2.0**-84


# ---------------------------------------------------------------- glu / prelu


def test_glu_gradient(device):
    gen = torch.Generator().manual_seed(502)
    hi = (torch.rand(3, 8, generator=gen, dtype=torch.float64) * 4 - 2).to(device)
    x = DDTensor(hi, torch.zeros_like(hi), requires_grad=True)
    F.glu(x, dim=1).sum().backward()
    ref_x = hi.clone().requires_grad_(True)
    F.glu(ref_x, dim=1).sum().backward()
    assert (x.grad.hi - ref_x.grad).abs().max().item() <= 1e-12
    assert isinstance(x.grad, DDTensor)
    # Precision on the two halves: glu(a,b)=a*sig(b), grad_a=sig(b),
    # grad_b=a*sig(b)*(1-sig(b)) (upstream is 1).
    gm = dd_to_mp(dd.DD(x.grad.hi, x.grad.lo))
    for i in range(3):
        for j in range(4):
            a = mpmath.mpf(float(hi[i, j]))
            b = mpmath.mpf(float(hi[i, j + 4]))
            ga, gb = _sig(b), a * _sig(b) * (1 - _sig(b))
            for got, ref in [(gm[i * 8 + j], ga), (gm[i * 8 + j + 4], gb)]:
                denom = abs(ref) if ref != 0 else mpmath.mpf(1)
                assert abs(float((got - ref) / denom)) <= 2.0**-86


def test_prelu_gradient(device):
    gen = torch.Generator().manual_seed(503)
    hi = (torch.rand(2, 4, 3, generator=gen, dtype=torch.float64) * 4 - 2).to(device)
    wv = (torch.rand(4, generator=gen, dtype=torch.float64) * 0.5 + 0.1).to(device)
    x = DDTensor(hi, torch.zeros_like(hi), requires_grad=True)
    w = DDTensor(wv, torch.zeros_like(wv), requires_grad=True)
    F.prelu(x, w).sum().backward()
    ref_x = hi.clone().requires_grad_(True)
    ref_w = wv.clone().requires_grad_(True)
    F.prelu(ref_x, ref_w).sum().backward()
    assert isinstance(x.grad, DDTensor) and isinstance(w.grad, DDTensor)
    assert (x.grad.hi - ref_x.grad).abs().max().item() <= 1e-12
    assert w.grad.shape == wv.shape
    assert (w.grad.hi - ref_w.grad).abs().max().item() <= 1e-12
