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


def rand_f64_grid(n, gen):
    """Well-conditioned float64 values in +-[0.5, 1.5) for matmul leaves."""
    mant = torch.rand(n, generator=gen, dtype=torch.float64) + 0.5
    sign = torch.where(torch.rand(n, generator=gen) < 0.5, -1.0, 1.0).double()
    return mant * sign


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


def test_abs_gradient_at_kink(device):
    # 異常系/kink: abs backward is grad * self.sgn(); torch.sgn(0) == 0, so the
    # subgradient at the exact non-differentiable point x == 0 is 0. Building an
    # exact-zero leaf (hi == lo == 0) exercises the kink deterministically.
    zero = torch.zeros(8, dtype=torch.float64, device=device)
    x = DDTensor(zero.clone(), zero.clone(), requires_grad=True)
    torch.abs(x).sum().backward()
    # grad = sgn(0) = 0, and it must be an exact DD zero (both components).
    assert (x.grad.hi == 0).all() and (x.grad.lo == 0).all()

    # Away from the kink the subgradient is the exact +-1 that sign selects,
    # across a wide magnitude spread and both signs.
    mixed_hi = torch.tensor(
        [1.0, -1.0, 3.5, -2.0, 1e-300, -1e-300, 7.0, -0.5],
        dtype=torch.float64,
        device=device,
    )
    y = DDTensor(mixed_hi.clone(), torch.zeros_like(mixed_hi), requires_grad=True)
    torch.abs(y).sum().backward()
    assert (y.grad.hi == torch.sign(mixed_hi)).all() and (y.grad.lo == 0).all()


# FLAGGED: relu's aten backward is threshold_backward(grad, result, 0), a
# structured kernel that reaches __torch_dispatch__ as aten.threshold_backward,
# for which NO DDTensor handler is registered (tensor.py: "autograd for these
# ops is a later phase"). So relu().backward() currently raises
# NotImplementedError. xfail(strict) keeps the mathematically correct
# expectation below unchanged and turns into an XPASS failure the moment a
# backward handler lands, alerting maintainers -- without softening anything.
@pytest.mark.xfail(
    raises=NotImplementedError,
    strict=True,
    reason="no aten.threshold_backward handler; relu backward unimplemented",
)
def test_relu_gradient_at_kink(device):
    # 異常系/kink: mathematically relu'(x) = 1 for x > 0, 0 for x <= 0, so at the
    # exact kink x == 0 the (sub)gradient is 0 and the leaf gradient of
    # sum(relu(x)) is the step function 1_{x>0}.
    hi = torch.tensor(
        [-2.0, -1e-9, 0.0, 1e-9, 2.0, 5.0, -0.5, 3.0],
        dtype=torch.float64,
        device=device,
    )
    x = DDTensor(hi.clone(), torch.zeros_like(hi), requires_grad=True)
    torch.relu(x).sum().backward()
    expected = (hi > 0).to(torch.float64)  # 0 at the kink and for x < 0
    assert (x.grad.hi == expected).all() and (x.grad.lo == 0).all()


def test_div_gradient_by_zero(device):
    # 異常系: gradients of x / y at y == 0. The analytic derivatives are
    # dx = 1/y and dy = -x/y**2, both singular at y == 0; the backward pass
    # replays them in DD, so the grads must be non-finite (inf/nan) exactly
    # where y == 0 and finite elsewhere.
    x_hi = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float64, device=device)
    y_hi = torch.tensor([0.0, 1.0, 0.0, 2.0], dtype=torch.float64, device=device)
    x = DDTensor(x_hi.clone(), torch.zeros_like(x_hi), requires_grad=True)
    y = DDTensor(y_hi.clone(), torch.zeros_like(y_hi), requires_grad=True)
    (x / y).sum().backward()
    zero = y_hi == 0
    # Where y == 0 both grads blow up; where y != 0 they equal 1/y and -x/y**2.
    assert (~torch.isfinite(x.grad.hi[zero])).all()
    assert (~torch.isfinite(y.grad.hi[zero])).all()
    keep = ~zero
    xm = dd_to_mp(dd.DD(x.hi[keep], x.lo[keep]))
    ym = dd_to_mp(dd.DD(y.hi[keep], y.lo[keep]))
    gx = dd_to_mp(dd.DD(x.grad.hi[keep], x.grad.lo[keep]))
    gy = dd_to_mp(dd.DD(y.grad.hi[keep], y.grad.lo[keep]))
    for a, b, ga, gb in zip(xm, ym, gx, gy):
        assert abs(float((ga - 1 / b) / (1 / b))) <= 2.0**-95
        ref = -a / (b * b)
        assert abs(float((gb - ref) / ref)) <= 2.0**-95


def test_mm_reused_leaf_accumulates(device):
    # 境界値/accumulation: a single leaf feeding two matmul uses must have its
    # gradient accumulated. For s = sum(A @ B) + sum(B @ C) with B (p x q) the
    # shared leaf, autograd sums the two mm backwards:
    #   dB = A^T @ ones(n,q) + ones(p,n) @ C^T   (both p x q), replayed in DD.
    gen = torch.Generator().manual_seed(160)
    n, p, q = 3, 4, 5
    a_hi = rand_f64_grid(n * p, gen).reshape(n, p)
    b_hi = rand_f64_grid(p * q, gen).reshape(p, q)
    c_hi = rand_f64_grid(q * n, gen).reshape(q, n)
    A = DDTensor(a_hi.to(device), torch.zeros_like(a_hi).to(device))
    B = DDTensor(
        b_hi.to(device), torch.zeros_like(b_hi).to(device), requires_grad=True
    )
    C = DDTensor(c_hi.to(device), torch.zeros_like(c_hi).to(device))
    ((A @ B).sum() + (B @ C).sum()).backward()
    # Reference: dB = A^T @ 1_{n x q} + 1_{p x n} @ C^T, in exact mpmath.
    a_l = a_hi.tolist()
    c_l = c_hi.tolist()
    refs = []
    for r in range(p):
        for col in range(q):
            term1 = sum((mpmath.mpf(a_l[i][r]) for i in range(n)), mpmath.mpf(0))
            term2 = sum((mpmath.mpf(c_l[col][j]) for j in range(n)), mpmath.mpf(0))
            refs.append(term1 + term2)
    _assert_grad(B.grad, refs, 2.0**-95)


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
