"""Gradient verification for all differentiable DDTensor operations.

Autograd records the standard aten derivative formulas above
__torch_dispatch__, and the backward pass executes those formulas in DD
arithmetic, so gradients come out as DDTensors. Each test checks the
gradient against the mpmath analytic derivative to tolerances far beyond
float64 resolution, proving both the wiring and the DD precision of the
backward pass.
"""

import mpmath
import pytest
import torch

import torch_dd as dd
from torch_dd import DDTensor

from helpers import dd_to_mp

mpmath.mp.prec = 256


def _leaf(n, seed, device, lo, hi):
    gen = torch.Generator().manual_seed(seed)
    u = torch.rand(n, generator=gen, dtype=torch.float64) * (hi - lo) + lo
    tail = u * (torch.rand(n, generator=gen, dtype=torch.float64) - 0.5) * 2.0**-52
    pair = dd.from_hilo(u.to(device), tail.to(device))
    return DDTensor(pair.hi, pair.lo, requires_grad=True)


def _assert_grad(grad, refs, tol):
    __tracebackhide__ = True
    assert isinstance(grad, DDTensor)
    vals = dd_to_mp(dd.DD(grad.hi, grad.lo))
    for v, r in zip(vals, refs):
        if r == 0:
            assert v == 0
        else:
            assert abs(float((v - r) / r)) <= tol


_UNARY = {
    "exp": (torch.exp, lambda v: mpmath.exp(v), (-5.0, 5.0), 2.0**-95),
    "log": (torch.log, lambda v: 1 / v, (0.1, 20.0), 2.0**-95),
    "sqrt": (torch.sqrt, lambda v: 1 / (2 * mpmath.sqrt(v)), (0.1, 50.0), 2.0**-95),
    "rsqrt": (torch.rsqrt, lambda v: -mpmath.mpf(0.5) * v ** mpmath.mpf(-1.5), (0.1, 50.0), 2.0**-93),
    "sin": (torch.sin, lambda v: mpmath.cos(v), (-6.0, 6.0), 2.0**-95),
    "cos": (torch.cos, lambda v: -mpmath.sin(v), (-6.0, 6.0), 2.0**-95),
    "tan": (torch.tan, lambda v: 1 + mpmath.tan(v) ** 2, (-1.2, 1.2), 2.0**-93),
    "sinh": (torch.sinh, lambda v: mpmath.cosh(v), (-3.0, 3.0), 2.0**-95),
    "cosh": (torch.cosh, lambda v: mpmath.sinh(v), (-3.0, 3.0), 2.0**-95),
    "tanh": (torch.tanh, lambda v: 1 - mpmath.tanh(v) ** 2, (-3.0, 3.0), 2.0**-93),
}


@pytest.mark.parametrize("name", sorted(_UNARY))
def test_unary_gradient(device, name):
    fn, deriv, (lo, hi), tol = _UNARY[name]
    x = _leaf(64, hash(name) % 1000, device, lo, hi)
    fn(x).sum().backward()
    refs = [deriv(v) for v in dd_to_mp(dd.DD(x.hi, x.lo))]
    _assert_grad(x.grad, refs, tol)


def test_exact_gradients(device):
    # d(-x) = -1 and d|x| = sign(x) are exact in DD.
    x = _leaf(32, 150, device, -5.0, 5.0)
    (-x).sum().backward()
    assert (x.grad.hi == -1.0).all() and (x.grad.lo == 0).all()
    y = _leaf(32, 151, device, -5.0, 5.0)
    torch.abs(y).sum().backward()
    assert (y.grad.hi == torch.sign(y.hi)).all() and (y.grad.lo == 0).all()


def test_div_gradients(device):
    x = _leaf(64, 152, device, 0.5, 10.0)
    y = _leaf(64, 153, device, 0.5, 10.0)
    (x / y).sum().backward()
    xm = dd_to_mp(dd.DD(x.hi, x.lo))
    ym = dd_to_mp(dd.DD(y.hi, y.lo))
    _assert_grad(x.grad, [1 / b for b in ym], 2.0**-95)
    _assert_grad(y.grad, [-a / (b * b) for a, b in zip(xm, ym)], 2.0**-95)


def test_pow_gradients(device):
    x = _leaf(64, 154, device, 0.5, 5.0)
    y = _leaf(64, 155, device, -2.0, 2.0)
    torch.pow(x, y).sum().backward()
    xm = dd_to_mp(dd.DD(x.hi, x.lo))
    ym = dd_to_mp(dd.DD(y.hi, y.lo))
    _assert_grad(x.grad, [b * a ** (b - 1) for a, b in zip(xm, ym)], 2.0**-92)
    _assert_grad(y.grad, [a**b * mpmath.log(a) for a, b in zip(xm, ym)], 2.0**-92)


def test_reused_operand_accumulates(device):
    # z = x*x + exp(x): the leaf gradient accumulates 2x + exp(x).
    x = _leaf(64, 156, device, -2.0, 2.0)
    (x * x + torch.exp(x)).sum().backward()
    refs = [2 * v + mpmath.exp(v) for v in dd_to_mp(dd.DD(x.hi, x.lo))]
    _assert_grad(x.grad, refs, 2.0**-95)


def test_chain_gradients(device):
    # z = exp(sin(x) * tanh(y)) exercises a multi-op backward chain.
    x = _leaf(64, 157, device, -1.0, 1.0)
    y = _leaf(64, 158, device, -2.0, 2.0)
    torch.exp(torch.sin(x) * torch.tanh(y)).sum().backward()
    xm = dd_to_mp(dd.DD(x.hi, x.lo))
    ym = dd_to_mp(dd.DD(y.hi, y.lo))
    zs = [mpmath.exp(mpmath.sin(a) * mpmath.tanh(b)) for a, b in zip(xm, ym)]
    _assert_grad(
        x.grad,
        [z * mpmath.cos(a) * mpmath.tanh(b) for z, a, b in zip(zs, xm, ym)],
        2.0**-92,
    )
    _assert_grad(
        y.grad,
        [z * mpmath.sin(a) * (1 - mpmath.tanh(b) ** 2) for z, a, b in zip(zs, xm, ym)],
        2.0**-92,
    )


def test_mm_gradients_through_ozaki(device):
    # 512^3 routes through the Ozaki engines on both devices; the backward
    # mm products must agree with the FP64-kernel path to DD accuracy.
    from torch_dd import ozaki

    def run():
        gen = torch.Generator().manual_seed(159)
        a_hi = (torch.rand(512, 512, generator=gen, dtype=torch.float64) + 0.5).to(device)
        b_hi = (torch.rand(512, 512, generator=gen, dtype=torch.float64) + 0.5).to(device)
        a = DDTensor(a_hi, torch.zeros_like(a_hi), requires_grad=True)
        b = DDTensor(b_hi, torch.zeros_like(b_hi), requires_grad=True)
        (a @ b).sum().backward()
        return a.grad, b.grad

    ga1, gb1 = run()
    prev = ozaki.is_enabled()
    ozaki.enable(False)
    try:
        ga2, gb2 = run()
    finally:
        ozaki.enable(prev)
    for g1, g2 in [(ga1, ga2), (gb1, gb2)]:
        diff = (g1.hi - g2.hi).abs() + (g1.lo - g2.lo).abs()
        assert (diff <= 2.0**-90 * torch.clamp(g2.hi.abs(), min=1.0)).all()
