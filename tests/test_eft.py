"""Exactness tests for the error-free transformations, verified with Fraction.

Every EFT must satisfy an *exact* algebraic identity (e.g. a + b == s + e as
rational numbers), so these tests use Fraction and require bit-exact results.
"""

import math
from fractions import Fraction

import torch

from torch_dd import split, two_prod, two_sum, quick_two_sum

from helpers import rand_f64


def _significand_bits(x: float) -> int:
    """Number of significant bits in the mantissa of x (trailing zeros stripped)."""
    if x == 0.0:
        return 0
    mant, _ = math.frexp(x)
    m = int(mant * 2**53)
    return m.bit_length() - (m & -m).bit_length() + 1


def test_two_sum_exact(device):
    gen = torch.Generator().manual_seed(0)
    a = rand_f64(512, gen, -200, 200).to(device)
    b = rand_f64(512, gen, -200, 200).to(device)
    s, e = two_sum(a, b)
    for av, bv, sv, ev in zip(
        a.cpu().tolist(), b.cpu().tolist(), s.cpu().tolist(), e.cpu().tolist()
    ):
        assert Fraction(av) + Fraction(bv) == Fraction(sv) + Fraction(ev)


def test_quick_two_sum_exact(device):
    gen = torch.Generator().manual_seed(1)
    x = rand_f64(512, gen, -100, 100)
    y = rand_f64(512, gen, -100, 100)
    # quick_two_sum requires |a| >= |b|.
    a = torch.where(x.abs() >= y.abs(), x, y).to(device)
    b = torch.where(x.abs() >= y.abs(), y, x).to(device)
    s, e = quick_two_sum(a, b)
    for av, bv, sv, ev in zip(
        a.cpu().tolist(), b.cpu().tolist(), s.cpu().tolist(), e.cpu().tolist()
    ):
        assert Fraction(av) + Fraction(bv) == Fraction(sv) + Fraction(ev)


def test_split_exact(device):
    gen = torch.Generator().manual_seed(2)
    a = rand_f64(512, gen, -300, 300)
    # Directed cases around the overflow-guard threshold (2**996 ~ 6.7e299)
    # and inside the top-binade band [2**1024 * (1 - 2**-27), DBL_MAX], where
    # the 26-bit rounding of hi lands on the next binade boundary.
    dbl_max = 1.7976931348623157e308
    band_edge = (1.0 - 2.0**-27) * 2.0**1023 * 2.0
    directed = torch.tensor(
        [
            1e300,
            -1.5e300,
            6.69e299,
            6.7e299,
            -1e308,
            dbl_max,
            -dbl_max,
            math.nextafter(dbl_max, 0.0),
            band_edge,
            -band_edge,
            math.nextafter(band_edge, 0.0),
        ],
        dtype=torch.float64,
    )
    a = torch.cat([a, directed]).to(device)
    hi, lo = split(a)
    for av, hv, lv in zip(a.cpu().tolist(), hi.cpu().tolist(), lo.cpu().tolist()):
        assert Fraction(av) == Fraction(hv) + Fraction(lv)
        assert _significand_bits(hv) <= 27
        assert _significand_bits(lv) <= 27


def test_two_prod_exact(device):
    gen = torch.Generator().manual_seed(3)
    a = rand_f64(512, gen, -150, 150).to(device)
    b = rand_f64(512, gen, -150, 150).to(device)
    p, e = two_prod(a, b)
    for av, bv, pv, ev in zip(
        a.cpu().tolist(), b.cpu().tolist(), p.cpu().tolist(), e.cpu().tolist()
    ):
        assert Fraction(av) * Fraction(bv) == Fraction(pv) + Fraction(ev)


def test_two_prod_exact_huge_operands(device):
    # Operands above 2**996 exercise the scaling branch inside split(),
    # and DBL_MAX exercises the top-binade fix-up.
    dbl_max = 1.7976931348623157e308
    a = torch.tensor(
        [1e300, -8e299, 1.2e301, 6.9e299, dbl_max, -dbl_max],
        dtype=torch.float64,
    ).to(device)
    b = torch.tensor(
        [3.5e-9, 2.0, -1.25e-4, 1e-300, 2.0**-30, 0.5],
        dtype=torch.float64,
    ).to(device)
    p, e = two_prod(a, b)
    for av, bv, pv, ev in zip(
        a.cpu().tolist(), b.cpu().tolist(), p.cpu().tolist(), e.cpu().tolist()
    ):
        assert Fraction(av) * Fraction(bv) == Fraction(pv) + Fraction(ev)
