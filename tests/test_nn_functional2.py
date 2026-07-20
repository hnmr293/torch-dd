"""Forward tests for the remaining 4b-1 nn.functional coverage:
margin-family losses, distances, random-mask variants, and the structural
category-A operations.
"""

import mpmath
import pytest
import torch
import torch.nn.functional as F

import torch_dd as dd
from torch_dd import DDTensor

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
    pair = dd.from_hilo(u.to(device), tail.to(device))
    return DDTensor(pair.hi.reshape(shape), pair.lo.reshape(shape))


def _mp(t):
    return dd_to_mp(dd.DD(t.hi, t.lo))


def _assert_close(t, refs, tol=TOL):
    __tracebackhide__ = True
    assert isinstance(t, DDTensor)
    vals = _mp(t)
    assert len(vals) == len(refs)
    for v, r in zip(vals, refs):
        if r == 0:
            assert v == 0
        else:
            assert abs(float((v - r) / r)) <= tol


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
    refs = [
        v if i % 2 == 0 else max(mpmath.mpf(0), 1 - v) for i, v in enumerate(xm)
    ]
    _assert_close(r, refs)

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


def test_soft_margin_and_multilabel_soft_margin(device):
    x = _leaf((4, 5), 223, device)
    y = torch.where(
        torch.rand(4, 5, generator=torch.Generator().manual_seed(224)) > 0.5, 1.0, -1.0
    ).double().to(device)
    r = F.soft_margin_loss(x, y, reduction="none")
    xm = _mp(x)
    ym = y.cpu().reshape(-1).tolist()
    refs = [mpmath.log(1 + mpmath.exp(-t * v)) for v, t in zip(xm, ym)]
    _assert_close(r, refs)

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

    def cos_i(i):
        ra = am[i * 5 : (i + 1) * 5]
        rb = bm[i * 5 : (i + 1) * 5]
        dot = sum(x * z for x, z in zip(ra, rb))
        return dot / mpmath.sqrt(
            (sum(v * v for v in ra) + eps2) * (sum(v * v for v in rb) + eps2)
        )

    refs = [
        (1 - cos_i(i)) if i % 2 == 0 else max(mpmath.mpf(0), cos_i(i) - mpmath.mpf(0.1))
        for i in range(6)
    ]
    _assert_close(r, refs, 2.0**-88)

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


def test_multi_margin_and_multilabel_margin(device):
    x = _leaf((3, 4), 230, device)
    t = torch.tensor([1, 0, 3], device=device)
    r = F.multi_margin_loss(x, t, p=1, margin=1.0, reduction="none")
    xm = _mp(x)
    refs = []
    for i, ti in enumerate(t.cpu().tolist()):
        row = xm[i * 4 : (i + 1) * 4]
        acc = mpmath.mpf(0)
        for j in range(4):
            if j != ti:
                acc += max(mpmath.mpf(0), 1 - row[ti] + row[j])
        refs.append(acc / 4)
    _assert_close(r, refs, 2.0**-90)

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
    logits = F.linear(x, w)
    ref = F.cross_entropy(logits, t, reduction="none")
    _assert_close(r, _mp(ref), 2.0**-88)


# ---------------------------------------------------------------- random


def test_dropout_variants(device):
    x = _leaf((4, 6, 5), 240, device, 1.0, 2.0)
    for fn in (F.dropout1d,):
        r = fn(x, p=0.5, training=True)
        assert isinstance(r, DDTensor)
        # Channel dropout: each (n, c) slice is all-zero or exactly x*2.
        for n in range(4):
            for c in range(6):
                sl = r.hi[n, c]
                assert (sl == 0).all() or (sl == x.hi[n, c] * 2).all()
    r = F.alpha_dropout(x, p=0.3, training=True)
    assert isinstance(r, DDTensor) and torch.isfinite(r.hi).all()
    r = F.feature_alpha_dropout(x, p=0.3, training=True)
    assert isinstance(r, DDTensor) and torch.isfinite(r.hi).all()
    x4 = _leaf((2, 3, 4, 4), 241, device, 1.0, 2.0)
    r = F.dropout2d(x4, p=0.5, training=True)
    for n in range(2):
        for c in range(3):
            sl = r.hi[n, c]
            assert (sl == 0).all() or (sl == x4.hi[n, c] * 2).all()


def test_rrelu(device):
    x = _leaf((64,), 242, device)
    r = F.rrelu(x, lower=0.1, upper=0.3, training=False)
    slope = (0.1 + 0.3) / 2
    xd = dd.DD(x.hi, x.lo)
    ref = dd.mul_d(xd, torch.full_like(x.hi, slope))
    neg = x.hi < 0
    assert (r.hi[~neg] == x.hi[~neg]).all()
    assert (r.hi[neg] == ref.hi[neg]).all()
    r = F.rrelu(x, lower=0.1, upper=0.3, training=True)
    ratio = r.hi[neg] / x.hi[neg]
    assert ((ratio >= 0.1 - 1e-12) & (ratio <= 0.3 + 1e-12)).all()
    assert (r.hi[~neg] == x.hi[~neg]).all()


def test_gumbel_softmax(device):
    x = _leaf((8, 5), 243, device)
    r = F.gumbel_softmax(x, tau=1.0, hard=False, dim=-1)
    assert isinstance(r, DDTensor)
    s = r.hi.sum(dim=-1)
    assert ((s - 1).abs() < 1e-12).all()
    r = F.gumbel_softmax(x, tau=1.0, hard=True, dim=-1)
    assert ((r.hi == 0) | (r.hi == 1)).all()
    assert (r.hi.sum(dim=-1) == 1).all()


# ---------------------------------------------------------------- structural


def test_pad_variants(device):
    x = _leaf((2, 3, 4), 250, device)
    r = F.pad(x, (1, 2), mode="constant", value=1.5)
    ref_hi = F.pad(x.hi, (1, 2), mode="constant", value=1.5)
    assert (r.hi == ref_hi).all()
    assert (r.lo[..., 0] == 0).all() and (r.lo[..., 1:5] == x.lo).all()
    x4 = _leaf((2, 3, 4, 4), 251, device)
    for mode in ("reflect", "replicate"):
        r = F.pad(x4, (1, 1, 1, 1), mode=mode)
        assert (r.hi == F.pad(x4.hi, (1, 1, 1, 1), mode=mode)).all()
        assert (r.lo == F.pad(x4.lo, (1, 1, 1, 1), mode=mode)).all()


def test_unfold_fold(device):
    x = _leaf((1, 2, 4, 4), 252, device)
    cols = F.unfold(x, kernel_size=2, stride=1)
    assert (cols.hi == F.unfold(x.hi, kernel_size=2, stride=1)).all()
    assert (cols.lo == F.unfold(x.lo, kernel_size=2, stride=1)).all()
    # fold sums overlapping patches; verify in DD against the functional sum.
    back = F.fold(cols, output_size=(4, 4), kernel_size=2, stride=1)
    ones = torch.ones(1, 2, 4, 4, dtype=torch.float64, device=device)
    mult = F.fold(F.unfold(ones, kernel_size=2, stride=1), (4, 4), 2, stride=1)
    prod = dd.mul_d(dd.DD(x.hi, x.lo), mult)
    assert isinstance(back, DDTensor)
    diff = (back.hi - prod.hi).abs() + (back.lo - prod.lo).abs()
    assert (diff <= 2.0**-100 * prod.hi.abs().clamp(min=1.0)).all()


def test_shuffles_and_embedding(device):
    x = _leaf((2, 6, 4), 253, device)
    r = F.channel_shuffle(x, 3)
    assert (r.hi == F.channel_shuffle(x.hi, 3)).all()
    assert (r.lo == F.channel_shuffle(x.lo, 3)).all()
    x4 = _leaf((1, 8, 3, 3), 254, device)
    r = F.pixel_shuffle(x4, 2)
    assert (r.hi == F.pixel_shuffle(x4.hi, 2)).all()
    r = F.pixel_unshuffle(F.pixel_shuffle(x4, 2), 2)
    assert (r.hi == x4.hi).all() and (r.lo == x4.lo).all()

    w = _leaf((10, 4), 255, device)
    idx = torch.tensor([[1, 3], [7, 0]], device=device)
    r = F.embedding(idx, w)
    assert (r.hi == w.hi[idx]).all() and (r.lo == w.lo[idx]).all()

    oh = F.one_hot(torch.tensor([0, 2, 1], device=device), num_classes=3)
    assert oh.dtype == torch.int64  # no DD involvement


def test_max_unpool(device):
    x = _leaf((1, 1, 4, 4), 256, device, 1.0, 2.0)
    pooled_hi, idx = F.max_pool2d(x.hi, 2, return_indices=True)
    pooled = DDTensor(pooled_hi, x.lo.reshape(1, 1, 4, 4)[..., ::2, ::2].contiguous() * 0)
    r = F.max_unpool2d(pooled, idx, 2)
    ref = F.max_unpool2d(pooled_hi, idx, 2)
    assert (r.hi == ref).all()


def test_affine_grid(device):
    theta = _leaf((1, 2, 3), 257, device, -1.0, 1.0)
    r = F.affine_grid(theta, [1, 1, 2, 2], align_corners=False)
    ref = F.affine_grid(theta.hi, [1, 1, 2, 2], align_corners=False)
    assert isinstance(r, DDTensor)
    assert ((r.hi - ref).abs() < 1e-12).all()
