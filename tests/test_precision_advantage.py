"""Demonstration tests: cases where plain float64 gives a wrong answer
while double-double is (approximately) correct.

Each test asserts BOTH sides: the float64 result is provably wrong, and the
DD result matches the mathematically exact value within DD accuracy.
"""

import mpmath
import torch

import torch_dd as dd


def test_cancellation(device):
    # (1 + 2**-60) - 1: float64 cannot even represent 1 + 2**-60, so the
    # difference collapses to 0. DD recovers 2**-60 exactly.
    one = torch.ones(1, dtype=torch.float64, device=device)
    tiny = torch.full_like(one, 2.0**-60)
    f64 = (one + tiny) - one
    assert (f64 == 0).all()  # wrong: the true value is 2**-60

    x = dd.add_d(dd.from_tensor(one), tiny)
    r = dd.sub(x, dd.from_tensor(one))
    assert (r.hi == 2.0**-60).all() and (r.lo == 0).all()


def test_sum(device):
    # Sequential float64 summation of [1e16, 1, 1, ..., 1, -1e16] absorbs
    # every 1.0 into 1e16 (ulp(1e16) = 2), yielding 0 instead of 1000.
    n_ones = 1000
    values = torch.cat(
        [
            torch.tensor([1e16], dtype=torch.float64),
            torch.ones(n_ones, dtype=torch.float64),
            torch.tensor([-1e16], dtype=torch.float64),
        ]
    ).to(device)
    # Left-to-right IEEE float64 fold as the deterministic baseline (device
    # reductions such as cumsum may reorder and partially escape the trap).
    f64 = 0.0
    for v in values.cpu().tolist():
        f64 += v
    assert f64 == 0.0  # wrong: the true sum is 1000

    r = dd.sum(dd.from_tensor(values))
    # 1e16 + k is exactly representable in DD, so the result is exact.
    assert r.hi.item() == float(n_ones) and r.lo.item() == 0.0


def test_product_difference(device):
    # (1 + 2**-27) * (1 - 2**-27) - 1 = -2**-54 exactly. In float64 the
    # product rounds (ties-to-even) to 1.0 and the difference becomes 0.
    a = torch.full((1,), 1.0 + 2.0**-27, dtype=torch.float64, device=device)
    b = torch.full((1,), 1.0 - 2.0**-27, dtype=torch.float64, device=device)
    one = torch.ones_like(a)
    f64 = a * b - one
    assert (f64 == 0).all()  # wrong: the true value is -2**-54

    r = dd.sub(dd.mul(dd.from_tensor(a), dd.from_tensor(b)), dd.from_tensor(one))
    assert (r.hi == -(2.0**-54)).all() and (r.lo == 0).all()


def test_quadratic_small_root(device):
    # Small-magnitude root of x**2 + b*x + c = 0 with b = 1e8, c = 1 via the
    # textbook formula (-b + sqrt(b*b - 4c)) / 2. The cancellation amplifies
    # the rounding error of sqrt by b/|root| = 1e16: float64 (2**-53) keeps
    # no correct digits, DD (2**-104) still keeps ~15.
    b = 1e8
    c = 1.0
    with mpmath.workprec(256):
        ref = (-mpmath.mpf(b) + mpmath.sqrt(mpmath.mpf(b) ** 2 - 4 * c)) / 2

    bt = torch.full((1,), b, dtype=torch.float64, device=device)
    f64 = (-bt + torch.sqrt(bt * bt - 4.0 * c)) / 2.0
    f64_rel = abs((mpmath.mpf(f64.item()) - ref) / ref)
    assert f64_rel > 1e-3  # essentially no correct digits

    # Same formula written with DDTensor operators, like builtin arithmetic.
    x = dd.ddtensor(bt)
    r = (-x + torch.sqrt(x * x - 4.0 * c)) / 2.0
    dd_val = mpmath.mpf(r.hi.item()) + mpmath.mpf(r.lo.item())
    dd_rel = abs((dd_val - ref) / ref)
    assert dd_rel < 1e-15  # bound: ~2**-104 * 1e16 ~ 5e-16
