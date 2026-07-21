"""Forward tests for the remaining 4b-1 nn.functional coverage:
margin-family losses, distances, random-mask variants, and the structural
category-A operations.

Two-layer verification: (1) hi must match plain-torch to float64 fidelity,
and (2) where a clean reference exists, the full DD value (hi + lo) is
checked against an INDEPENDENT mpmath implementation of the same formula.
Structural ops (pad/unfold/fold/shuffles/embedding/max_unpool/affine_grid)
are pure rearrangements/accumulations, so both hi and lo are verified
exactly rather than only through an f64 tolerance.
"""

import mpmath
import pytest
import torch
import torch.nn.functional as F

from torch_dd import DDTensor, core

from helpers import dd_to_mp

mpmath.mp.prec = 256

TOL = 2.0**-92


def _leaf(shape, seed, device, lo=-3.0, hi=3.0):
    gen = torch.Generator().manual_seed(seed)
    n = 1
    for s in shape:
        n *= s
    u = torch.rand(n, generator=gen, dtype=torch.float64) * (hi - lo) + lo
    tail = u * (torch.rand(n, generator=gen, dtype=torch.float64) - 0.5) * 2.0**-52
    pair = core.from_hilo(u.to(device), tail.to(device))
    return DDTensor(pair.hi.reshape(shape), pair.lo.reshape(shape))


def _mp(t):
    return dd_to_mp(core._DD(t.hi, t.lo))


def _assert_close(t, refs, tol=TOL):
    __tracebackhide__ = True
    assert isinstance(t, DDTensor)
    vals = _mp(t)
    assert len(vals) == len(refs), (len(vals), len(refs))
    for v, r in zip(vals, refs):
        if r == 0:
            assert v == 0
        else:
            assert abs(float((v - r) / r)) <= tol


def _assert_exact(t, refs):
    """Every DD element must equal its mpf reference exactly (structural ops
    that only rearrange or exactly accumulate the input words)."""
    __tracebackhide__ = True
    assert isinstance(t, DDTensor)
    vals = _mp(t)
    assert len(vals) == len(refs), (len(vals), len(refs))
    for v, r in zip(vals, refs):
        assert v == r, (v, r)


# ---------------------------------------------------------------- margins


def test_hinge_embedding_and_margin_ranking(device):
    x = _leaf((16,), 220, device, 0.1, 3.0)
    y = torch.where(
        torch.arange(16, device=device) % 2 == 0,
        torch.ones(16, dtype=torch.float64, device=device),
        -torch.ones(16, dtype=torch.float64, device=device),
    )
    r = F.hinge_embedding_loss(x, y, margin=1.0, reduction="none")
    xm = _mp(x)
    refs = [v if i % 2 == 0 else max(mpmath.mpf(0), 1 - v) for i, v in enumerate(xm)]
    _assert_close(r, refs)
    # 正常系: sum / mean reductions collapse the per-element loss.
    _assert_close(
        F.hinge_embedding_loss(x, y, margin=1.0, reduction="sum"),
        [sum(refs, mpmath.mpf(0))],
    )
    _assert_close(
        F.hinge_embedding_loss(x, y, margin=1.0, reduction="mean"),
        [sum(refs, mpmath.mpf(0)) / 16],
    )

    a = _leaf((16,), 221, device)
    b = _leaf((16,), 222, device)
    r = F.margin_ranking_loss(a, b, y, margin=0.5, reduction="none")
    am, bm = _mp(a), _mp(b)
    ym = [1.0 if i % 2 == 0 else -1.0 for i in range(16)]
    refs = [
        max(mpmath.mpf(0), -yv * (av - bv) + mpmath.mpf(0.5))
        for av, bv, yv in zip(am, bm, ym)
    ]
    _assert_close(r, refs)
    _assert_close(
        F.margin_ranking_loss(a, b, y, margin=0.5, reduction="mean"),
        [sum(refs, mpmath.mpf(0)) / 16],
    )


def test_hinge_margin_boundary(device):
    # 境界値: exercise the hinge kink where the argument is exactly 0.
    #   hinge_embedding (y=-1): loss = max(0, margin - x); kink at x = margin.
    #   margin_ranking:  loss = max(0, -y*(a-b) + margin); kink at that = 0.
    margin = 1.25
    # x chosen so margin - x is exactly 0, slightly + and slightly - (in DD).
    xs = torch.tensor(
        [margin, margin - 0.5, margin + 0.5], dtype=torch.float64, device=device
    )
    x = DDTensor(xs, torch.zeros_like(xs))
    y = -torch.ones(3, dtype=torch.float64, device=device)  # all y = -1
    r = F.hinge_embedding_loss(x, y, margin=margin, reduction="none")
    xm = _mp(x)
    refs = [max(mpmath.mpf(0), mpmath.mpf(margin) - v) for v in xm]
    # First entry sits exactly on the kink: reference is an exact 0.
    assert refs[0] == 0
    _assert_close(r, refs)

    # margin_ranking at the kink: pick a, b, y so -y*(a-b)+margin == 0 exactly.
    a = torch.tensor([1.0, 2.0, 0.5], dtype=torch.float64, device=device)
    b = torch.tensor([1.0 - margin, 2.0, 0.5], dtype=torch.float64, device=device)
    ad = DDTensor(a, torch.zeros_like(a))
    bd = DDTensor(b, torch.zeros_like(b))
    yr = torch.tensor([1.0, 1.0, -1.0], dtype=torch.float64, device=device)
    r = F.margin_ranking_loss(ad, bd, yr, margin=margin, reduction="none")
    am, bm = _mp(ad), _mp(bd)
    ym = yr.cpu().tolist()
    refs = [
        max(mpmath.mpf(0), -mpmath.mpf(yv) * (av - bv) + mpmath.mpf(margin))
        for av, bv, yv in zip(am, bm, ym)
    ]
    # entry 0: -(1)*(1 - (1-margin)) + margin = -margin + margin = 0.
    assert refs[0] == 0
    _assert_close(r, refs)


def test_soft_margin_and_multilabel_soft_margin(device):
    x = _leaf((4, 5), 223, device)
    y = (
        torch.where(
            torch.rand(4, 5, generator=torch.Generator().manual_seed(224)) > 0.5,
            1.0,
            -1.0,
        )
        .double()
        .to(device)
    )
    r = F.soft_margin_loss(x, y, reduction="none")
    xm = _mp(x)
    ym = y.cpu().reshape(-1).tolist()
    refs = [mpmath.log(1 + mpmath.exp(-t * v)) for v, t in zip(xm, ym)]
    _assert_close(r, refs)
    # 正常系: sum / mean reductions.
    _assert_close(F.soft_margin_loss(x, y, reduction="sum"), [sum(refs, mpmath.mpf(0))])
    _assert_close(
        F.soft_margin_loss(x, y, reduction="mean"), [sum(refs, mpmath.mpf(0)) / 20]
    )

    t01 = ((y + 1) / 2).to(device)
    r = F.multilabel_soft_margin_loss(x, t01, reduction="none")
    refs2 = []
    for i in range(4):
        acc = mpmath.mpf(0)
        for j in range(5):
            v = xm[i * 5 + j]
            t = (ym[i * 5 + j] + 1) / 2
            sig = 1 / (1 + mpmath.exp(-v))
            acc += t * mpmath.log(sig) + (1 - t) * mpmath.log(1 - sig)
        refs2.append(-acc / 5)
    _assert_close(r, refs2, 2.0**-90)
    _assert_close(
        F.multilabel_soft_margin_loss(x, t01, reduction="mean"),
        [sum(refs2, mpmath.mpf(0)) / 4],
        2.0**-90,
    )


def test_cosine_embedding_and_triplet(device):
    a = _leaf((6, 5), 225, device)
    b = _leaf((6, 5), 226, device)
    y = torch.where(
        torch.arange(6, device=device) % 2 == 0,
        torch.ones(6, dtype=torch.float64, device=device),
        -torch.ones(6, dtype=torch.float64, device=device),
    )
    r = F.cosine_embedding_loss(a, b, y, margin=0.1, reduction="none")
    am, bm = _mp(a), _mp(b)

    # torch's decomposition adds eps**2 (float32(1e-6)**2) to each squared
    # norm before the sqrt; mirror it exactly.
    eps2 = mpmath.mpf(9.999999960041972e-13)

    def cos_i(am, bm, i):
        ra = am[i * 5 : (i + 1) * 5]
        rb = bm[i * 5 : (i + 1) * 5]
        dot = sum(x * z for x, z in zip(ra, rb))
        return dot / mpmath.sqrt(
            (sum(v * v for v in ra) + eps2) * (sum(v * v for v in rb) + eps2)
        )

    refs = [
        (
            (1 - cos_i(am, bm, i))
            if i % 2 == 0
            else max(mpmath.mpf(0), cos_i(am, bm, i) - mpmath.mpf(0.1))
        )
        for i in range(6)
    ]
    _assert_close(r, refs, 2.0**-88)
    # 正常系: mean reduction.
    _assert_close(
        F.cosine_embedding_loss(a, b, y, margin=0.1, reduction="mean"),
        [sum(refs, mpmath.mpf(0)) / 6],
        2.0**-88,
    )

    anc = _leaf((4, 5), 227, device)
    pos = _leaf((4, 5), 228, device)
    neg = _leaf((4, 5), 229, device)
    r = F.triplet_margin_loss(anc, pos, neg, margin=1.0, reduction="none")
    ancm, posm, negm = _mp(anc), _mp(pos), _mp(neg)

    def dist(u, v, i):
        return mpmath.sqrt(
            sum(
                (a - b + mpmath.mpf(1e-6)) ** 2
                for a, b in zip(u[i * 5 : (i + 1) * 5], v[i * 5 : (i + 1) * 5])
            )
        )

    refs = [
        max(mpmath.mpf(0), dist(ancm, posm, i) - dist(ancm, negm, i) + 1)
        for i in range(4)
    ]
    _assert_close(r, refs, 2.0**-88)
    _assert_close(
        F.triplet_margin_loss(anc, pos, neg, margin=1.0, reduction="mean"),
        [sum(refs, mpmath.mpf(0)) / 4],
        2.0**-88,
    )


def test_cosine_embedding_zero_vector(device):
    # 異常系: a fully-zero input vector. torch's eps**2 offset keeps the
    # denominator nonzero (sqrt(eps2 * |b|**2)), so cos = 0 / nonzero = 0 and
    # the loss stays finite; verify against the same eps-regularized formula.
    a_hi = torch.zeros(2, 4, dtype=torch.float64, device=device)
    a = DDTensor(a_hi, torch.zeros_like(a_hi))  # row 0 and 1 both zero vectors
    b = _leaf((2, 4), 260, device)
    y = torch.tensor([1.0, -1.0], dtype=torch.float64, device=device)
    r = F.cosine_embedding_loss(a, b, y, margin=0.2, reduction="none")
    bm = _mp(b)
    eps2 = mpmath.mpf(9.999999960041972e-13)

    def cos_i(i):
        rb = bm[i * 4 : (i + 1) * 4]
        # dot with the zero vector is exactly 0.
        return mpmath.mpf(0) / mpmath.sqrt(
            (mpmath.mpf(0) + eps2) * (sum(v * v for v in rb) + eps2)
        )

    # y=+1 -> 1 - cos = 1; y=-1 -> max(0, cos - margin) = max(0, -0.2) = 0.
    refs = [1 - cos_i(0), max(mpmath.mpf(0), cos_i(1) - mpmath.mpf(0.2))]
    assert refs[0] == 1 and refs[1] == 0
    _assert_close(r, refs, 2.0**-88)


def test_triplet_zero_distance(device):
    # 異常系: anchor == positive gives a zero-norm difference. torch adds a
    # 1e-6 offset to each coordinate difference before squaring, so the
    # positive distance is sqrt(D * 1e-12) rather than 0 -> loss stays finite.
    anc = _leaf((3, 5), 261, device)
    neg = _leaf((3, 5), 262, device)
    pos = DDTensor(anc.hi.clone(), anc.lo.clone())  # positive identical to anchor
    r = F.triplet_margin_loss(anc, pos, neg, margin=1.0, reduction="none")
    ancm, negm = _mp(anc), _mp(neg)

    def dist(u, v, i):
        return mpmath.sqrt(
            sum(
                (a - b + mpmath.mpf(1e-6)) ** 2
                for a, b in zip(u[i * 5 : (i + 1) * 5], v[i * 5 : (i + 1) * 5])
            )
        )

    d_pos = mpmath.sqrt(sum((mpmath.mpf(1e-6)) ** 2 for _ in range(5)))
    refs = [max(mpmath.mpf(0), d_pos - dist(ancm, negm, i) + 1) for i in range(3)]
    _assert_close(r, refs, 2.0**-88)


def test_multi_margin_and_multilabel_margin(device):
    x = _leaf((3, 4), 230, device)
    t = torch.tensor([1, 0, 3], device=device)
    r = F.multi_margin_loss(x, t, p=1, margin=1.0, reduction="none")
    xm = _mp(x)

    def mm_ref(xm, t_list, p, margin):
        out = []
        for i, ti in enumerate(t_list):
            row = xm[i * 4 : (i + 1) * 4]
            acc = mpmath.mpf(0)
            for j in range(4):
                if j != ti:
                    h = max(mpmath.mpf(0), mpmath.mpf(margin) - row[ti] + row[j])
                    acc += h**2 if p == 2 else h
            out.append(acc / 4)
        return out

    refs = mm_ref(xm, t.cpu().tolist(), 1, 1.0)
    _assert_close(r, refs, 2.0**-90)
    # 正常系: mean reduction.
    _assert_close(
        F.multi_margin_loss(x, t, p=1, margin=1.0, reduction="mean"),
        [sum(refs, mpmath.mpf(0)) / 3],
        2.0**-90,
    )
    # 境界値/正常系: p=2 squares the hinge.
    r2 = F.multi_margin_loss(x, t, p=2, margin=1.0, reduction="none")
    _assert_close(r2, mm_ref(xm, t.cpu().tolist(), 2, 1.0), 2.0**-88)

    t2 = torch.tensor([[1, 2, -1, -1], [0, -1, -1, -1], [3, 0, -1, -1]], device=device)
    r = F.multilabel_margin_loss(x, t2, reduction="none")
    refs2 = []
    for i in range(3):
        row = xm[i * 4 : (i + 1) * 4]
        targets = [v for v in t2[i].cpu().tolist() if v >= 0]
        acc = mpmath.mpf(0)
        for j in range(4):
            if j not in targets:
                for ti in targets:
                    acc += max(mpmath.mpf(0), 1 - (row[ti] - row[j]))
        refs2.append(acc / 4)
    _assert_close(r, refs2, 2.0**-90)
    _assert_close(
        F.multilabel_margin_loss(x, t2, reduction="mean"),
        [sum(refs2, mpmath.mpf(0)) / 3],
        2.0**-90,
    )


# ---------------------------------------------------------------- distances


def test_pdist_and_bilinear(device):
    x = _leaf((4, 5), 231, device)
    r = F.pdist(x)
    xm = _mp(x)
    refs = []
    for i in range(4):
        for j in range(i + 1, 4):
            refs.append(
                mpmath.sqrt(
                    sum(
                        (a - b) ** 2
                        for a, b in zip(
                            xm[i * 5 : (i + 1) * 5], xm[j * 5 : (j + 1) * 5]
                        )
                    )
                )
            )
    _assert_close(r, refs, 2.0**-88)
    # 境界値: p=1 pdist takes a different (abs-sum) code path.
    r1 = F.pdist(x, p=1.0)
    refs1 = []
    for i in range(4):
        for j in range(i + 1, 4):
            refs1.append(
                sum(
                    abs(a - b)
                    for a, b in zip(xm[i * 5 : (i + 1) * 5], xm[j * 5 : (j + 1) * 5])
                )
            )
    _assert_close(r1, refs1, 2.0**-88)

    a = _leaf((3, 4), 232, device)
    b = _leaf((3, 5), 233, device)
    w = _leaf((2, 4, 5), 234, device)
    bias = _leaf((2,), 235, device)
    r = F.bilinear(a, b, w, bias)
    am, bm, wm, biasm = _mp(a), _mp(b), _mp(w), _mp(bias)
    refs = []
    for n in range(3):
        for o in range(2):
            acc = biasm[o]
            for i in range(4):
                for j in range(5):
                    acc += am[n * 4 + i] * wm[o * 20 + i * 5 + j] * bm[n * 5 + j]
            refs.append(acc)
    _assert_close(r, refs, 2.0**-88)


def test_linear_cross_entropy(device):
    x = _leaf((5, 3), 236, device)
    w = _leaf((4, 3), 237, device)
    t = torch.tensor([0, 3, 1, 1, 2], device=device)
    r = F.linear_cross_entropy(x, w, t, reduction="none")
    xm, wm = _mp(x), _mp(w)
    # Independent mpmath reference: logits = x @ w.T, then cross entropy
    # (log_softmax + NLL) per row, rather than reusing torch's own output.
    refs = []
    for i in range(5):
        logits = [
            sum(xm[i * 3 + d] * wm[c * 3 + d] for d in range(3)) for c in range(4)
        ]
        m = max(logits)
        lse = m + mpmath.log(sum(mpmath.exp(li - m) for li in logits))
        refs.append(lse - logits[t[i].item()])
    _assert_close(r, refs, 2.0**-88)
    # 正常系: mean reduction.
    r_mean = F.linear_cross_entropy(x, w, t)
    _assert_close(r_mean, [sum(refs, mpmath.mpf(0)) / 5], 2.0**-88)


# ---------------------------------------------------------------- random


def test_dropout_variants(device):
    x = _leaf((4, 6, 5), 240, device, 1.0, 2.0)
    xm = _mp(x)
    for fn in (F.dropout1d,):
        r = fn(x, p=0.5, training=True)
        assert isinstance(r, DDTensor)
        # Channel dropout: each (n, c) slice is all-zero or exactly x*2 in DD
        # (mask applied identically to hi and lo -> check the full value).
        for n in range(4):
            for c in range(6):
                sl_hi = r.hi[n, c]
                if (sl_hi == 0).all():
                    assert (r.lo[n, c] == 0).all()
                else:
                    scaled = core.mul_d(
                        core._DD(x.hi[n, c], x.lo[n, c]),
                        torch.full_like(x.hi[n, c], 2.0),
                    )
                    assert (r.hi[n, c] == scaled.hi).all()
                    assert (r.lo[n, c] == scaled.lo).all()
    # alpha_dropout / feature_alpha_dropout in EVAL mode are the identity;
    # check both hi and lo pass through bit-for-bit (a real DD assertion).
    r = F.alpha_dropout(x, p=0.3, training=False)
    assert isinstance(r, DDTensor)
    assert (r.hi == x.hi).all() and (r.lo == x.lo).all()
    r = F.feature_alpha_dropout(x, p=0.3, training=False)
    assert (r.hi == x.hi).all() and (r.lo == x.lo).all()
    # In training mode we can only assert survivors keep their DD value and
    # dropped positions are the affine constant a*x + b (alpha dropout keeps
    # a fixed negative constant, not 0); at minimum the result is finite in
    # both words. (Kept masks are non-reproducible, so no full DD reference.)
    r = F.alpha_dropout(x, p=0.3, training=True)
    assert isinstance(r, DDTensor)
    assert torch.isfinite(r.hi).all() and torch.isfinite(r.lo).all()
    r = F.feature_alpha_dropout(x, p=0.3, training=True)
    assert isinstance(r, DDTensor)
    assert torch.isfinite(r.hi).all() and torch.isfinite(r.lo).all()
    # dropout2d: (n, c) spatial slices survive as x*2 (DD) or vanish to 0.
    x4 = _leaf((2, 3, 4, 4), 241, device, 1.0, 2.0)
    r = F.dropout2d(x4, p=0.5, training=True)
    for n in range(2):
        for c in range(3):
            if (r.hi[n, c] == 0).all():
                assert (r.lo[n, c] == 0).all()
            else:
                scaled = core.mul_d(
                    core._DD(x4.hi[n, c], x4.lo[n, c]),
                    torch.full_like(x4.hi[n, c], 2.0),
                )
                assert (r.hi[n, c] == scaled.hi).all()
                assert (r.lo[n, c] == scaled.lo).all()


def test_rrelu(device):
    x = _leaf((64,), 242, device)
    r = F.rrelu(x, lower=0.1, upper=0.3, training=False)
    slope = (0.1 + 0.3) / 2
    xd = core._DD(x.hi, x.lo)
    ref = core.mul_d(xd, torch.full_like(x.hi, slope))
    neg = x.hi < 0
    # Positive half is the exact identity in DD (hi and lo unchanged).
    assert (r.hi[~neg] == x.hi[~neg]).all()
    assert (r.lo[~neg] == x.lo[~neg]).all()
    # Negative half is x * slope evaluated in DD -> check hi AND lo.
    assert (r.hi[neg] == ref.hi[neg]).all()
    assert (r.lo[neg] == ref.lo[neg]).all()
    r = F.rrelu(x, lower=0.1, upper=0.3, training=True)
    ratio = r.hi[neg] / x.hi[neg]
    assert ((ratio >= 0.1 - 1e-12) & (ratio <= 0.3 + 1e-12)).all()
    assert (r.hi[~neg] == x.hi[~neg]).all()
    assert (r.lo[~neg] == x.lo[~neg]).all()


def test_gumbel_softmax(device):
    x = _leaf((8, 5), 243, device)
    r = F.gumbel_softmax(x, tau=1.0, hard=False, dim=-1)
    assert isinstance(r, DDTensor)
    # softmax rows sum to 1 to full DD precision (not merely in hi): sum the
    # DD values per row and compare against an exact 1.
    vals = _mp(r)
    for i in range(8):
        row = vals[i * 5 : (i + 1) * 5]
        s = sum(row, mpmath.mpf(0))
        assert abs(float(s - 1)) <= 2.0**-100
        # every probability lies in [0, 1] in the full DD value.
        for v in row:
            assert v >= 0 and v <= 1
    r = F.gumbel_softmax(x, tau=1.0, hard=True, dim=-1)
    # Hard sample: mathematically exactly one 1.0 per row and the rest zeros.
    # The straight-through path computes (y_hard - y_soft) + y_soft in DD;
    # (a - b) + b is not guaranteed bit-exact in double-double, so verify the
    # DD value ROUNDS to the correct one-hot within a few ULP rather than
    # demanding lo == 0 exactly. hi lands exactly on 0/1 (baseline invariant).
    assert ((r.hi == 0) | (r.hi == 1)).all()
    assert (r.hi.sum(dim=-1) == 1).all()
    vals = _mp(r)
    for i in range(8):
        row = vals[i * 5 : (i + 1) * 5]
        # exactly one entry near 1, the others near 0, summing to 1 in DD.
        ones = [v for v in row if abs(float(v - 1)) <= 2.0**-100]
        zeros = [v for v in row if abs(float(v)) <= 2.0**-100]
        assert len(ones) == 1 and len(zeros) == 4
        assert abs(float(sum(row, mpmath.mpf(0)) - 1)) <= 2.0**-100


# ---------------------------------------------------------------- structural


def test_pad_variants(device):
    x = _leaf((2, 3, 4), 250, device)
    r = F.pad(x, (1, 2), mode="constant", value=1.5)
    ref_hi = F.pad(x.hi, (1, 2), mode="constant", value=1.5)
    assert (r.hi == ref_hi).all()
    # Constant-padded cells carry value in hi and an exact 0 in lo; the
    # interior copies both original words exactly.
    assert (r.lo[..., 0] == 0).all() and (r.lo[..., 1:5] == x.lo).all()
    assert (r.hi[..., 1:5] == x.hi).all()

    # 境界値: zero pad is a no-op on both words.
    r0 = F.pad(x, (0, 0), mode="constant", value=7.0)
    assert (r0.hi == x.hi).all() and (r0.lo == x.lo).all()

    # 異常系: negative pad crops; both hi and lo are cropped consistently.
    rc = F.pad(x, (-1, -1), mode="constant", value=0.0)
    assert (rc.hi == x.hi[..., 1:3]).all()
    assert (rc.lo == x.lo[..., 1:3]).all()

    # reflect / replicate route through per-component passthrough, so hi and
    # lo are rearranged identically and exactly (境界値: the edge rows).
    x4 = _leaf((2, 3, 4, 4), 251, device)
    for mode in ("reflect", "replicate"):
        r = F.pad(x4, (1, 1, 1, 1), mode=mode)
        assert (r.hi == F.pad(x4.hi, (1, 1, 1, 1), mode=mode)).all()
        assert (r.lo == F.pad(x4.lo, (1, 1, 1, 1), mode=mode)).all()
    # 1-D reflect/replicate on a 3-D input (single spatial axis edges).
    for mode in ("reflect", "replicate"):
        r = F.pad(x, (2, 1), mode=mode)
        assert (r.hi == F.pad(x.hi, (2, 1), mode=mode)).all()
        assert (r.lo == F.pad(x.lo, (2, 1), mode=mode)).all()
    # 3-D replicate on a 5-D input (replication_pad3d path).
    x5 = _leaf((1, 2, 3, 3, 3), 258, device)
    r = F.pad(x5, (1, 1, 1, 1, 1, 1), mode="replicate")
    assert (r.hi == F.pad(x5.hi, (1, 1, 1, 1, 1, 1), mode="replicate")).all()
    assert (r.lo == F.pad(x5.lo, (1, 1, 1, 1, 1, 1), mode="replicate")).all()


def test_unfold_fold(device):
    x = _leaf((1, 2, 4, 4), 252, device)
    cols = F.unfold(x, kernel_size=2, stride=1)
    # im2col is a pure gather: hi and lo carry the exact source words.
    assert (cols.hi == F.unfold(x.hi, kernel_size=2, stride=1)).all()
    assert (cols.lo == F.unfold(x.lo, kernel_size=2, stride=1)).all()

    # fold sums overlapping patches in DD. fold(unfold(x))[pos] adds `count`
    # identical copies of x[pos], so the exact result is count * x[pos] where
    # count is the overlap multiplicity (an integer, hence an EXACT scaling).
    # Build the reference from the plain-torch overlap map (independent
    # structural fact) times the exact mpmath input value.
    back = F.fold(cols, output_size=(4, 4), kernel_size=2, stride=1)
    assert isinstance(back, DDTensor)
    ones = torch.ones(1, 2, 4, 4, dtype=torch.float64, device=device)
    mult = F.fold(F.unfold(ones, kernel_size=2, stride=1), (4, 4), 2, stride=1)
    counts = mult.reshape(-1).cpu().tolist()
    xm = _mp(x)
    refs = [int(round(c)) * v for c, v in zip(counts, xm)]
    _assert_close(back, refs, 2.0**-100)

    # A non-overlapping fold (stride == kernel) reproduces x exactly.
    x2 = _leaf((1, 3, 4, 4), 259, device)
    cols2 = F.unfold(x2, kernel_size=2, stride=2)
    back2 = F.fold(cols2, output_size=(4, 4), kernel_size=2, stride=2)
    _assert_exact(back2, _mp(x2))


def test_shuffles_and_embedding(device):
    x = _leaf((2, 6, 4), 253, device)
    r = F.channel_shuffle(x, 3)
    # Pure permutations: hi and lo are shuffled identically and exactly.
    assert (r.hi == F.channel_shuffle(x.hi, 3)).all()
    assert (r.lo == F.channel_shuffle(x.lo, 3)).all()
    x4 = _leaf((1, 8, 3, 3), 254, device)
    r = F.pixel_shuffle(x4, 2)
    assert (r.hi == F.pixel_shuffle(x4.hi, 2)).all()
    assert (r.lo == F.pixel_shuffle(x4.lo, 2)).all()  # lo was previously unchecked
    # unshuffle . shuffle is the identity on both words.
    r = F.pixel_unshuffle(F.pixel_shuffle(x4, 2), 2)
    assert (r.hi == x4.hi).all() and (r.lo == x4.lo).all()

    w = _leaf((10, 4), 255, device)
    idx = torch.tensor([[1, 3], [7, 0]], device=device)
    r = F.embedding(idx, w)
    # embedding is a row gather: exact in both words.
    assert (r.hi == w.hi[idx]).all() and (r.lo == w.lo[idx]).all()
    # 異常系: padding_idx does not alter the forward gather (rows are copied
    # verbatim regardless), so the DD result is still an exact gather.
    r_pad = F.embedding(idx, w, padding_idx=0)
    assert (r_pad.hi == w.hi[idx]).all() and (r_pad.lo == w.lo[idx]).all()

    oh = F.one_hot(torch.tensor([0, 2, 1], device=device), num_classes=3)
    assert oh.dtype == torch.int64  # integer op, no DD involvement
    assert oh.tolist() == [[1, 0, 0], [0, 0, 1], [0, 1, 0]]


def test_max_unpool(device):
    # Give the pooled tensor a genuinely nonzero lo so the scatter is tested
    # in full DD (the previous test forced lo = 0 and never exercised lo).
    x = _leaf((1, 1, 4, 4), 256, device, 1.0, 2.0)
    pooled_hi, idx = F.max_pool2d(x.hi, 2, return_indices=True)
    lo_at = x.lo.reshape(1, 1, 4, 4)[..., ::2, ::2].contiguous()
    pooled = DDTensor(pooled_hi, lo_at)
    r = F.max_unpool2d(pooled, idx, 2)
    assert isinstance(r, DDTensor)
    # Independent reference: an all-zero grid with the pooled DD values
    # written at the recorded argmax positions (a pure scatter).
    exp_hi = torch.zeros(1, 1, 4, 4, dtype=torch.float64, device=device)
    exp_lo = torch.zeros_like(exp_hi)
    flat_hi = exp_hi.reshape(-1)
    flat_lo = exp_lo.reshape(-1)
    for k, pos in enumerate(idx.reshape(-1).cpu().tolist()):
        flat_hi[pos] = pooled_hi.reshape(-1)[k]
        flat_lo[pos] = lo_at.reshape(-1)[k]
    assert (r.hi == exp_hi).all()
    assert (r.lo == exp_lo).all()  # lo was previously unverified


def test_affine_grid(device):
    theta = _leaf((1, 2, 3), 257, device, -1.0, 1.0)
    H, W = 2, 2
    r = F.affine_grid(theta, [1, 1, H, W], align_corners=False)
    assert isinstance(r, DDTensor)
    ref_hi = F.affine_grid(theta.hi, [1, 1, H, W], align_corners=False)
    # hi fidelity to plain torch.
    assert ((r.hi - ref_hi).abs() < 1e-12).all()

    # Full-DD reference: grid[y, x] = base3[y, x] @ theta.T, where base3 is
    # the identity affine grid (an exact float64 tensor queried from ATen)
    # augmented with a homogeneous 1. The contraction runs in DD, so we build
    # an INDEPENDENT mpmath value from the exact base coords and theta.
    eye = torch.zeros(1, 2, 3, dtype=torch.float64, device=device)
    eye[0, 0, 0] = 1.0
    eye[0, 1, 1] = 1.0
    base = torch.ops.aten.affine_grid_generator(eye, [1, 1, H, W], False)
    base = base.reshape(H * W, 2).cpu()
    theta_m = _mp(theta)  # length 6: [a, b, c, d, e, f]
    a, b, c, d, e, f = theta_m
    refs = []
    for p in range(H * W):
        gx = mpmath.mpf(float(base[p, 0]))
        gy = mpmath.mpf(float(base[p, 1]))
        # output x = a*gx + b*gy + c ; output y = d*gx + e*gy + f.
        refs.append(a * gx + b * gy + c)
        refs.append(d * gx + e * gy + f)
    _assert_close(r, refs, 2.0**-100)
