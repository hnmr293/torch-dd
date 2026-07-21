"""Demonstration tests: cases where plain float64 gives a wrong answer
while double-double is (approximately) correct.

Each test asserts BOTH sides: the float64 result is provably wrong, and the
DD result matches the mathematically exact value within DD accuracy.
"""

import mpmath
import torch

from torch_dd import DDTensor, core, ddtensor


def test_cancellation(device):
    # (1 + 2**-60) - 1: float64 cannot even represent 1 + 2**-60, so the
    # difference collapses to 0. DD recovers 2**-60 exactly.
    one = torch.ones(1, dtype=torch.float64, device=device)
    tiny = torch.full_like(one, 2.0**-60)
    f64 = (one + tiny) - one
    assert (f64 == 0).all()  # wrong: the true value is 2**-60

    x = core.add_d(core.from_tensor(one), tiny)
    r = core.sub(x, core.from_tensor(one))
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

    r = core.sum(core.from_tensor(values))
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

    r = core.sub(
        core.mul(core.from_tensor(a), core.from_tensor(b)), core.from_tensor(one)
    )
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
    x = ddtensor(bt)
    r = (-x + torch.sqrt(x * x - 4.0 * c)) / 2.0
    dd_val = mpmath.mpf(r.hi.item()) + mpmath.mpf(r.lo.item())
    dd_rel = abs((dd_val - ref) / ref)
    assert dd_rel < 1e-15  # bound: ~2**-104 * 1e16 ~ 5e-16


def test_top_binade_cancellation(device):
    # 境界値: DBL_MAX - (DBL_MAX - delta) with delta = 2**900, far below
    # half an ulp of DBL_MAX (ulp = 2**971), so float64 rounds DBL_MAX - delta
    # straight back to DBL_MAX and the outer subtraction collapses to 0. DD
    # carries the difference exactly, exercising split()'s top-binade fix-up on
    # operands sitting at the overflow edge.
    dbl_max = 1.7976931348623157e308
    delta = 2.0**900
    big = torch.full((1,), dbl_max, dtype=torch.float64, device=device)
    d = torch.full((1,), delta, dtype=torch.float64, device=device)

    f64 = big - (big - d)
    assert (f64 == 0).all()  # wrong: the true value is delta

    # DBL_MAX - delta is exactly (hi = DBL_MAX, lo = -delta) in DD, so
    # recovering delta is exact.
    inner = core.sub(core.from_tensor(big), core.from_tensor(d))
    r = core.sub(core.from_tensor(big), inner)
    assert (r.hi == delta).all() and (r.lo == 0).all()


def test_subnormal_boundary_product(device):
    # 境界値: the test_product_difference cancellation scaled deep into the
    # subnormal-result band. a = (1 + 2**-27) * 2**-500, b = (1 - 2**-27) *
    # 2**-500, so a*b = (1 - 2**-54) * 2**-1000 = 2**-1000 - 2**-1054. float64
    # rounds that product back to 2**-1000 (the low term is well below the
    # local ulp), and the cancellation against 2**-1000 collapses to 0. Both
    # operands have 28-bit significands, so the exact product needs 55 bits and
    # two_prod's error term is nonzero: DD recovers -2**-1054 exactly — a
    # subnormal, still far above the 2**-1074 floor, represented without loss.
    a = torch.full(
        (1,), (1.0 + 2.0**-27) * 2.0**-500, dtype=torch.float64, device=device
    )
    b = torch.full(
        (1,), (1.0 - 2.0**-27) * 2.0**-500, dtype=torch.float64, device=device
    )
    anchor = torch.full((1,), 2.0**-1000, dtype=torch.float64, device=device)

    f64 = a * b - anchor
    assert (f64 == 0).all()  # wrong: the true value is -2**-1054

    prod = core.mul(core.from_tensor(a), core.from_tensor(b))
    r = core.sub(prod, core.from_tensor(anchor))
    assert (r.hi == -(2.0**-1054)).all() and (r.lo == 0).all()


def test_softmax_neg_inf_masking(device):
    # 異常系: -inf mask sentinels are the standard attention-masking idiom.
    # A naive DD subtraction of the row max would compute -inf - finite and
    # poison both words with NaN; the library's guarded path keeps the masked
    # entries at an exact zero probability while the unmasked ones stay in full
    # DD precision. Compared against an independent mpmath softmax.
    logits = torch.tensor(
        [[1.0, 2.0, float("-inf"), 0.5]], dtype=torch.float64, device=device
    )
    xt = DDTensor(logits, torch.zeros_like(logits))
    probs = torch.softmax(xt, dim=1)

    with mpmath.workprec(256):
        exps = [
            mpmath.exp(mpmath.mpf(v)) for v in (1.0, 2.0, mpmath.mpf("-inf"), 0.5)
        ]  # exp(-inf) = 0
        total = sum(exps, mpmath.mpf(0))
        ref = [e / total for e in exps]

    got_hi = probs.hi.reshape(-1).cpu().tolist()
    got_lo = probs.lo.reshape(-1).cpu().tolist()
    # Masked slot is exactly zero (no NaN poisoning).
    assert got_hi[2] == 0.0 and got_lo[2] == 0.0
    for i, (gh, gl, r) in enumerate(zip(got_hi, got_lo, ref)):
        v = mpmath.mpf(gh) + mpmath.mpf(gl)
        if r == 0:
            assert v == 0
        else:
            assert abs((v - r) / r) <= 2.0**-100, i
