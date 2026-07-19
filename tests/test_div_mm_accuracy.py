"""Accuracy safety net for div and mm ahead of performance work.

These tests pin the accuracy contract of div and mm with harder inputs
than the base suites, so an optimized algorithm or kernel that degrades
accuracy is caught. They must pass for whichever backend is active.
"""

import mpmath
import pytest
import torch

import torch_dd as dd

from helpers import DIV_TOL, assert_close_mp, dd_to_mp, rand_dd

N = 256


def test_div_wide_exponents(device):
    # Quotients spanning ~340 orders of magnitude in both directions.
    gen = torch.Generator().manual_seed(80)
    x = rand_dd(N, gen, -280, 280, device)
    y = rand_dd(N, gen, -280, 280, device)
    refs = [a / b for a, b in zip(dd_to_mp(x), dd_to_mp(y))]
    assert_close_mp(dd.div(x, y), refs, DIV_TOL)


def test_div_directed_cases(device):
    # Powers of two, near-1 divisors, huge/tiny magnitudes, y with lo = 0,
    # and x == y. All stay within the documented exponent domain.
    xs = [1.0, 3.0, 1e300, 1e-290, 7.1, -5.5, 1.0 + 2.0**-30, 6.0]
    ys = [3.0, 3.0, 7e299, 3e-290, 7.1, 2.0**-500, 1.0 - 2.0**-30, 2.0**100]
    x = dd.from_tensor(torch.tensor(xs, dtype=torch.float64, device=device))
    y = dd.from_tensor(torch.tensor(ys, dtype=torch.float64, device=device))
    refs = [mpmath.mpf(a) / mpmath.mpf(b) for a, b in zip(xs, ys)]
    assert_close_mp(dd.div(x, y), refs, DIV_TOL)


def test_div_full_dd_operands(device):
    # Divisors whose lo parts materially matter: y = 1 + eps with eps far
    # below float64 resolution. 1 / (1 + eps) ~ 1 - eps must be recovered.
    eps = 2.0**-70
    one = torch.ones(4, dtype=torch.float64, device=device)
    y = dd.from_hilo(one, torch.full_like(one, eps))
    x = dd.from_tensor(one)
    ref = 1 / (1 + mpmath.mpf(2) ** -70)
    assert_close_mp(dd.div(x, y), [ref] * 4, DIV_TOL)


def test_mm_large_k(device):
    # k = 512 matches the benchmark regime; per-element error must stay
    # within the sequential-accumulation bound O(k * 2**-105).
    gen = torch.Generator().manual_seed(81)
    k = 512
    a_flat = rand_dd(2 * k, gen, -10, 10, device)
    b_flat = rand_dd(k * 2, gen, -10, 10, device)
    a = dd.DD(a_flat.hi.reshape(2, k), a_flat.lo.reshape(2, k))
    b = dd.DD(b_flat.hi.reshape(k, 2), b_flat.lo.reshape(k, 2))
    c = dd.mm(a, b)
    a_mp = _rows(a)
    b_mp = _rows(b)
    vals = dd_to_mp(c)
    idx = 0
    for i in range(2):
        for j in range(2):
            terms = [a_mp[i][kk] * b_mp[kk][j] for kk in range(k)]
            ref = sum(terms, mpmath.mpf(0))
            bound = 2 * k * 2.0**-105 * float(sum(abs(t) for t in terms))
            assert abs(float(vals[idx] - ref)) <= bound
            idx += 1


def test_mm_cancellation_columns(device):
    # Columns that cancel: b has paired +v / -v entries, so each output is
    # the sum of k/2 tiny residuals; absolute bound via the term magnitudes.
    gen = torch.Generator().manual_seed(82)
    k = 128
    a_flat = rand_dd(1 * k, gen, 0, 10, device)
    a = dd.DD(a_flat.hi.reshape(1, k), a_flat.lo.reshape(1, k))
    half = rand_dd(k // 2, gen, 0, 10, device)
    b_hi = torch.stack([half.hi, -half.hi], dim=1).reshape(k, 1)
    b_lo = torch.stack([half.lo, -half.lo], dim=1).reshape(k, 1)
    b = dd.DD(b_hi.contiguous(), b_lo.contiguous())
    c = dd.mm(a, b)
    a_mp = _rows(a)
    b_mp = _rows(b)
    terms = [a_mp[0][kk] * b_mp[kk][0] for kk in range(k)]
    ref = sum(terms, mpmath.mpf(0))
    bound = 2 * k * 2.0**-105 * float(sum(abs(t) for t in terms))
    val = dd_to_mp(c)[0]
    assert abs(float(val - ref)) <= bound


def _rows(x):
    his = x.hi.cpu().tolist()
    los = x.lo.cpu().tolist()
    return [
        [mpmath.mpf(h) + mpmath.mpf(l) for h, l in zip(rh, rl)]
        for rh, rl in zip(his, los)
    ]
