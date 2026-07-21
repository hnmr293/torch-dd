"""Exactness tests for the error-free transformations, verified with Fraction.

Every EFT must satisfy an *exact* algebraic identity (e.g. a + b == s + e as
rational numbers), so these tests use Fraction and require bit-exact results.
"""

import math
from fractions import Fraction

import torch

from torch_dd.eft import quick_two_sum, split, two_prod, two_sum

from helpers import rand_f64


def _significand_bits(x: float) -> int:
    """Number of significant bits in the mantissa of x (trailing zeros stripped)."""
    if x == 0.0:
        return 0
    mant, _ = math.frexp(x)
    m = int(mant * 2**53)
    return m.bit_length() - (m & -m).bit_length() + 1


# --------------------------------------------------------------------- two_sum


def test_two_sum_exact(device):
    gen = torch.Generator().manual_seed(0)
    a = rand_f64(512, gen, -200, 200).to(device)
    b = rand_f64(512, gen, -200, 200).to(device)
    s, e = two_sum(a, b)
    for av, bv, sv, ev in zip(
        a.cpu().tolist(), b.cpu().tolist(), s.cpu().tolist(), e.cpu().tolist()
    ):
        assert Fraction(av) + Fraction(bv) == Fraction(sv) + Fraction(ev)


def test_two_sum_directed(device):
    """境界値: zeros, sign combinations, exact cancellation, huge/tiny mixes,
    equal magnitudes, and subnormals must all keep a + b == s + e exactly and,
    for a normalized result, keep |e| <= ulp(s)/2."""
    # Note: pairs are kept below DBL_MAX so s stays finite (two_sum's error
    # term becomes nan under overflow, which the EFT does not claim to handle).
    a = torch.tensor(
        [
            0.0,
            0.0,
            1.0,
            -1.0,
            1.0,
            1.0,
            3.0,
            1.0,
            2.0**53,
            2.0**53,
            1e308,
            -1e308,
            2.0**-1022,
            2.0**-1074,
            2.0**-1074,
            5.0,
        ],
        dtype=torch.float64,
    ).to(device)
    b = torch.tensor(
        [
            0.0,
            1.0,
            0.0,
            1.0,
            -1.0,
            2.0**-53,
            -3.0,
            1.0,
            1.0,
            -1.0,
            1e307,
            1e308,
            2.0**-1074,
            2.0**-1074,
            -(2.0**-1074),
            5.0,
        ],
        dtype=torch.float64,
    ).to(device)
    s, e = two_sum(a, b)
    for av, bv, sv, ev in zip(
        a.cpu().tolist(), b.cpu().tolist(), s.cpu().tolist(), e.cpu().tolist()
    ):
        assert Fraction(av) + Fraction(bv) == Fraction(sv) + Fraction(ev)
        # Normalization: the error must be no larger than half an ulp of s.
        if sv != 0.0 and math.isfinite(sv):
            _, exp = math.frexp(sv)
            assert abs(Fraction(ev)) <= Fraction(1, 2) * Fraction(2) ** (exp - 53)


def test_two_sum_commutative(device):
    """two_sum(a, b) and two_sum(b, a) yield the identical (s, e) pair."""
    gen = torch.Generator().manual_seed(4)
    a = rand_f64(512, gen, -200, 200).to(device)
    b = rand_f64(512, gen, -200, 200).to(device)
    s1, e1 = two_sum(a, b)
    s2, e2 = two_sum(b, a)
    assert (s1 == s2).all() and (e1 == e2).all()


# --------------------------------------------------------------- quick_two_sum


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


def test_quick_two_sum_directed(device):
    """境界値: the two documented preconditions |a| >= |b| and a == 0, plus a
    zero addend and exact-cancellation cases. a == 0 with arbitrary b is exact
    because s = b and e = b - (b - 0) = 0."""
    a = torch.tensor(
        [0.0, 0.0, 0.0, 1.0, 1.0, -1.0, 2.0**53, 3.0, 2.0**-1022],
        dtype=torch.float64,
    ).to(device)
    b = torch.tensor(
        [0.0, 1.0, -7.5, 0.0, -1.0, 2.0**-53, 1.0, -3.0, 2.0**-1074],
        dtype=torch.float64,
    ).to(device)
    s, e = quick_two_sum(a, b)
    for av, bv, sv, ev in zip(
        a.cpu().tolist(), b.cpu().tolist(), s.cpu().tolist(), e.cpu().tolist()
    ):
        assert Fraction(av) + Fraction(bv) == Fraction(sv) + Fraction(ev)


# ----------------------------------------------------------------------- split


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


def test_split_directed_small_and_zero(device):
    """境界値: zero, powers of two, tiny/subnormal, and both signs. split must
    stay exact with each part carrying at most 27 significand bits; split(0)
    must be an exact (0, 0)."""
    a = torch.tensor(
        [
            0.0,
            1.0,
            -1.0,
            2.0**-1000,
            -(2.0**-1000),
            2.0**-1022,  # smallest normal
            2.0**-1074,  # smallest positive subnormal
            -(2.0**-1074),
            1.5,
            math.pi,
            0.1,
        ],
        dtype=torch.float64,
    ).to(device)
    hi, lo = split(a)
    for av, hv, lv in zip(a.cpu().tolist(), hi.cpu().tolist(), lo.cpu().tolist()):
        assert Fraction(av) == Fraction(hv) + Fraction(lv)
        assert _significand_bits(hv) <= 27
        assert _significand_bits(lv) <= 27
    assert hi.cpu().tolist()[0] == 0.0 and lo.cpu().tolist()[0] == 0.0


# -------------------------------------------------------------------- two_prod


def test_two_prod_exact(device):
    gen = torch.Generator().manual_seed(3)
    a = rand_f64(512, gen, -150, 150).to(device)
    b = rand_f64(512, gen, -150, 150).to(device)
    p, e = two_prod(a, b)
    for av, bv, pv, ev in zip(
        a.cpu().tolist(), b.cpu().tolist(), p.cpu().tolist(), e.cpu().tolist()
    ):
        assert Fraction(av) * Fraction(bv) == Fraction(pv) + Fraction(ev)


def test_two_prod_directed(device):
    """境界値: zeros, unit, sign combinations, and exact products (power-of-two
    scalings and the classic (1+2**-27)(1-2**-27) whose product needs the error
    term). Operands and products stay in the normal range so the EFT is exact;
    the subnormal-product regime is out of contract and not exercised here."""
    a = torch.tensor(
        [
            0.0,
            1.0,
            -1.0,
            2.0,
            3.0,
            1.0 + 2.0**-27,
            1.0 - 2.0**-27,
            2.0**200,
            2.0**-200,
            math.pi,
            -7.0,
        ],
        dtype=torch.float64,
    ).to(device)
    b = torch.tensor(
        [
            5.0,
            5.0,
            5.0,
            0.5,
            7.0,
            1.0 - 2.0**-27,
            1.0 + 2.0**-27,
            2.0**-100,
            2.0**100,
            math.e,
            0.0,
        ],
        dtype=torch.float64,
    ).to(device)
    p, e = two_prod(a, b)
    for av, bv, pv, ev in zip(
        a.cpu().tolist(), b.cpu().tolist(), p.cpu().tolist(), e.cpu().tolist()
    ):
        assert Fraction(av) * Fraction(bv) == Fraction(pv) + Fraction(ev)


def test_two_prod_error_is_low_word(device):
    """The rounding error e must be no larger than half an ulp of p, i.e.
    p = fl(a*b) is the correctly rounded product and e captures the remainder."""
    gen = torch.Generator().manual_seed(5)
    a = rand_f64(512, gen, -150, 150).to(device)
    b = rand_f64(512, gen, -150, 150).to(device)
    p, e = two_prod(a, b)
    for pv, ev in zip(p.cpu().tolist(), e.cpu().tolist()):
        if pv != 0.0 and math.isfinite(pv):
            _, exp = math.frexp(pv)
            assert abs(Fraction(ev)) <= Fraction(1, 2) * Fraction(2) ** (exp - 53)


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
