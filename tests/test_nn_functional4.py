"""Forward tests for 4b-3: attention, interpolation, grid_sample,
embedding_bag, and ctc_loss.

Two-layer verification: hi must match the plain-torch result to float64
accuracy (semantic fidelity to ATen's formulas), and where a clean mpmath
reference exists the full DD value is checked against it.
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


def _leaf(shape, seed, device, lo=-2.0, hi=2.0):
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


def _fidelity(r, plain, tol=1e-12):
    __tracebackhide__ = True
    assert isinstance(r, DDTensor)
    assert r.hi.shape == plain.shape
    denom = plain.abs().clamp(min=1.0)
    assert ((r.hi - plain).abs() / denom <= tol).all()


# ---------------------------------------------------------------- attention


def test_scaled_dot_product_attention(device):
    q = _leaf((2, 3, 4, 5), 400, device)
    k = _leaf((2, 3, 6, 5), 401, device)
    v = _leaf((2, 3, 6, 5), 402, device)
    r = F.scaled_dot_product_attention(q, k, v)
    _fidelity(r, F.scaled_dot_product_attention(q.hi, k.hi, v.hi))
    r = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    _fidelity(r, F.scaled_dot_product_attention(q.hi, k.hi, v.hi, is_causal=True))
    mask = torch.rand(4, 6, generator=torch.Generator().manual_seed(403)) > 0.3
    mask = mask.to(device)
    r = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    _fidelity(
        r, F.scaled_dot_product_attention(q.hi, k.hi, v.hi, attn_mask=mask)
    )


def test_sdpa_dd_precision(device):
    # Small case verified against an mpmath softmax-attention reference.
    q = _leaf((1, 1, 2, 3), 404, device)
    k = _leaf((1, 1, 4, 3), 405, device)
    v = _leaf((1, 1, 4, 3), 406, device)
    r = F.scaled_dot_product_attention(q, k, v)
    qm, km, vm = _mp(q), _mp(k), _mp(v)
    # torch computes the softmax scale as a float64 constant.
    scale = mpmath.mpf(1.0 / math.sqrt(3))
    refs = []
    for i in range(2):
        scores = []
        for j in range(4):
            s = sum(qm[i * 3 + d] * km[j * 3 + d] for d in range(3)) * scale
            scores.append(s)
        m = max(scores)
        es = [mpmath.exp(s - m) for s in scores]
        tot = sum(es, mpmath.mpf(0))
        for d in range(3):
            refs.append(sum(es[j] * vm[j * 3 + d] for j in range(4)) / tot)
    # The CUDA route uses torch's math decomposition, which applies the
    # scale by multiplying q and k each with sqrt(scale) in float64 — a
    # semantically different f64 constant. Accept either formulation.
    refs_split = []
    c = mpmath.mpf(math.sqrt(1.0 / math.sqrt(3)))
    for i in range(2):
        scores = []
        for j in range(4):
            s = sum((qm[i * 3 + d] * c) * (km[j * 3 + d] * c) for d in range(3))
            scores.append(s)
        m = max(scores)
        es = [mpmath.exp(s - m) for s in scores]
        tot = sum(es, mpmath.mpf(0))
        for d in range(3):
            refs_split.append(sum(es[j] * vm[j * 3 + d] for j in range(4)) / tot)
    for got, ref, ref2 in zip(_mp(r), refs, refs_split):
        err = min(abs(float((got - ref) / ref)), abs(float((got - ref2) / ref2)))
        assert err <= 2.0**-88


def test_multi_head_attention_forward(device):
    e, nh, L, S = 6, 2, 3, 4
    q = _leaf((L, 1, e), 407, device)
    k = _leaf((S, 1, e), 408, device)
    v = _leaf((S, 1, e), 409, device)
    w_in = _leaf((3 * e, e), 410, device)
    b_in = _leaf((3 * e,), 411, device)
    w_out = _leaf((e, e), 412, device)
    b_out = _leaf((e,), 413, device)
    r, weights = F.multi_head_attention_forward(
        q, k, v, e, nh, w_in, b_in, None, None, False, 0.0, w_out, b_out,
        need_weights=True,
    )
    ref, ref_w = F.multi_head_attention_forward(
        q.hi, k.hi, v.hi, e, nh, w_in.hi, b_in.hi, None, None, False, 0.0,
        w_out.hi, b_out.hi, need_weights=True,
    )
    _fidelity(r, ref)
    _fidelity(weights, ref_w)


# ---------------------------------------------------------------- interpolate


def test_interpolate_modes(device):
    x1 = _leaf((1, 2, 7), 420, device)
    x2 = _leaf((1, 2, 5, 6), 421, device)
    x3 = _leaf((1, 1, 3, 4, 4), 422, device)
    cases = [
        (x1, dict(size=12, mode="nearest")),
        (x1, dict(size=12, mode="nearest-exact")),
        (x1, dict(size=12, mode="linear", align_corners=False)),
        (x1, dict(size=12, mode="linear", align_corners=True)),
        (x1, dict(size=4, mode="area")),
        (x2, dict(size=(8, 9), mode="nearest")),
        (x2, dict(size=(8, 9), mode="bilinear", align_corners=False)),
        (x2, dict(size=(8, 9), mode="bilinear", align_corners=True)),
        (x2, dict(size=(3, 4), mode="bilinear", align_corners=False, antialias=True)),
        (x2, dict(size=(8, 9), mode="bicubic", align_corners=False)),
        (x2, dict(size=(3, 3), mode="area")),
        (x2, dict(size=(3, 4), mode="bicubic", align_corners=False, antialias=True)),
        (x3, dict(size=(5, 6, 6), mode="nearest")),
        (x3, dict(size=(5, 6, 6), mode="nearest-exact")),
        (x3, dict(size=(5, 6, 6), mode="trilinear", align_corners=False)),
        (x3, dict(size=(2, 2, 2), mode="area")),
        (x1, dict(scale_factor=1.7, mode="linear", align_corners=False)),
        (x2, dict(scale_factor=0.6, mode="bilinear", align_corners=False)),
    ]
    for x, kw in cases:
        r = F.interpolate(x, **kw)
        ref = F.interpolate(x.hi, **kw)
        _fidelity(r, ref)


def test_interpolate_dd_precision(device):
    # The interpolation weights are ATen's own float64 weights (they cannot
    # be recomputed portably: the shipped kernels contract the coordinate
    # arithmetic with fma). Query them by resampling identity basis vectors
    # with the plain op; the DD part under test is the weighted combination.
    x = _leaf((1, 1, 5), 423, device)
    r = F.interpolate(x, size=9, mode="linear", align_corners=False)
    eye = torch.eye(5, dtype=torch.float64, device=device).reshape(5, 1, 5)
    w = torch.ops.aten.upsample_linear1d(eye, [9], False)[:, 0, :]
    xm = _mp(x)
    for i, got in enumerate(_mp(r)):
        ref = sum(mpmath.mpf(float(w[c, i])) * xm[c] for c in range(5))
        assert abs(float(got - ref)) <= 2.0**-100 * max(1.0, abs(float(ref)))


# ---------------------------------------------------------------- grid_sample


def test_grid_sample(device):
    x = _leaf((1, 2, 5, 5), 430, device)
    gen = torch.Generator().manual_seed(431)
    grid = (torch.rand(1, 3, 4, 2, generator=gen, dtype=torch.float64) * 2.4 - 1.2).to(
        device
    )
    for mode in ("bilinear", "nearest", "bicubic"):
        for pad in ("zeros", "border", "reflection"):
            for ac in (False, True):
                r = F.grid_sample(
                    x, grid, mode=mode, padding_mode=pad, align_corners=ac
                )
                ref = F.grid_sample(
                    x.hi, grid, mode=mode, padding_mode=pad, align_corners=ac
                )
                _fidelity(r, ref, tol=1e-11)


def test_grid_sample_3d(device):
    x = _leaf((1, 2, 3, 4, 4), 434, device)
    gen = torch.Generator().manual_seed(435)
    grid = (
        torch.rand(1, 2, 2, 3, 3, generator=gen, dtype=torch.float64) * 2.4 - 1.2
    ).to(device)
    for mode in ("bilinear", "nearest"):
        for pad in ("zeros", "border", "reflection"):
            for ac in (False, True):
                r = F.grid_sample(
                    x, grid, mode=mode, padding_mode=pad, align_corners=ac
                )
                ref = F.grid_sample(
                    x.hi, grid, mode=mode, padding_mode=pad, align_corners=ac
                )
                _fidelity(r, ref, tol=1e-11)


def test_grid_sample_dd_precision(device):
    # In-bounds bilinear sampling with exactly representable coordinates.
    x = _leaf((1, 1, 4, 4), 432, device)
    grid = torch.tensor(
        [[[[-0.25, 0.5], [0.125, -0.75]]]], dtype=torch.float64, device=device
    )
    r = F.grid_sample(x, grid, mode="bilinear", align_corners=True)
    xm = _mp(x)
    refs = []
    for gx, gy in [(-0.25, 0.5), (0.125, -0.75)]:
        sx = (gx + 1) / 2 * 3
        sy = (gy + 1) / 2 * 3
        x0, y0 = int(math.floor(sx)), int(math.floor(sy))
        lx, ly = mpmath.mpf(sx - x0), mpmath.mpf(sy - y0)
        acc = mpmath.mpf(0)
        for dy in (0, 1):
            for dx in (0, 1):
                wy = ly if dy else 1 - ly
                wx = lx if dx else 1 - lx
                acc += wy * wx * xm[(y0 + dy) * 4 + (x0 + dx)]
        refs.append(acc)
    for got, ref in zip(_mp(r), refs):
        assert abs(float((got - ref) / ref)) <= 2.0**-95


# ---------------------------------------------------------------- embedding_bag


def test_embedding_bag(device):
    w = _leaf((10, 4), 440, device)
    idx = torch.tensor([1, 3, 5, 2, 2, 8, 0], device=device)
    offsets = torch.tensor([0, 3, 3, 5], device=device)
    wm = _mp(w)
    bags = [[1, 3, 5], [], [2, 2], [8, 0]]
    for mode in ("sum", "mean", "max"):
        r = F.embedding_bag(idx, w, offsets, mode=mode)
        assert isinstance(r, DDTensor) and r.shape == (4, 4)
        refs = []
        for bag in bags:
            for d in range(4):
                vals = [wm[i * 4 + d] for i in bag]
                if not vals:
                    refs.append(mpmath.mpf(0))
                elif mode == "sum":
                    refs.append(sum(vals, mpmath.mpf(0)))
                elif mode == "mean":
                    refs.append(sum(vals, mpmath.mpf(0)) / len(vals))
                else:
                    refs.append(max(vals))
        for got, ref in zip(_mp(r), refs):
            if ref == 0:
                assert got == 0
            else:
                assert abs(float((got - ref) / ref)) <= 2.0**-95
    # per_sample_weights (sum mode only)
    psw = _leaf((7,), 441, device, 0.5, 1.5)
    r = F.embedding_bag(idx, w, offsets, mode="sum", per_sample_weights=psw)
    pm = _mp(psw)
    pos = 0
    refs = []
    for bag_i, bag in enumerate(bags):
        start = [0, 3, 3, 5][bag_i]
        for d in range(4):
            refs.append(
                sum(
                    (pm[start + j] * wm[i * 4 + d] for j, i in enumerate(bag)),
                    mpmath.mpf(0),
                )
            )
    for got, ref in zip(_mp(r), refs):
        if ref == 0:
            assert got == 0
        else:
            assert abs(float((got - ref) / ref)) <= 2.0**-92


# ---------------------------------------------------------------- ctc_loss


def _ctc_ref(logp, targets, blank=0):
    # mpmath forward algorithm for one sample; logp is (T, C) mpf log-probs.
    ext = [blank]
    for t in targets:
        ext.extend([t, blank])
    S = len(ext)
    ninf = mpmath.mpf("-inf")

    def lse(vals):
        vals = [v for v in vals if v != ninf]
        if not vals:
            return ninf
        m = max(vals)
        return m + mpmath.log(sum(mpmath.exp(v - m) for v in vals))

    alpha = [ninf] * S
    alpha[0] = logp[0][ext[0]]
    if S > 1:
        alpha[1] = logp[0][ext[1]]
    for t in range(1, len(logp)):
        new = [ninf] * S
        for s in range(S):
            terms = [alpha[s]]
            if s >= 1:
                terms.append(alpha[s - 1])
            if s >= 2 and ext[s] != blank and ext[s] != ext[s - 2]:
                terms.append(alpha[s - 2])
            new[s] = lse(terms) + logp[t][ext[s]]
        alpha = new
    return -lse([alpha[S - 1], alpha[S - 2] if S > 1 else ninf])


def test_ctc_loss(device):
    T, C, N = 6, 5, 2
    x = _leaf((T, N, C), 450, device)
    logp = F.log_softmax(x, dim=2)
    targets = torch.tensor([[1, 2, 3], [3, 1, 0]], device=device)
    input_lengths = torch.tensor([6, 5], device=device)
    target_lengths = torch.tensor([3, 2], device=device)
    r = F.ctc_loss(
        logp, targets, input_lengths, target_lengths, blank=0, reduction="none"
    )
    assert isinstance(r, DDTensor) and r.shape == (2,)
    lm = _mp(logp)

    def sample_logp(n, upto):
        return [
            [lm[(t * N + n) * C + c] for c in range(C)] for t in range(upto)
        ]

    ref0 = _ctc_ref(sample_logp(0, 6), [1, 2, 3])
    ref1 = _ctc_ref(sample_logp(1, 5), [3, 1])
    for got, ref in zip(_mp(r), [ref0, ref1]):
        assert abs(float((got - ref) / ref)) <= 2.0**-90
    # Fidelity against plain torch.
    plain = F.ctc_loss(
        logp.hi, targets, input_lengths, target_lengths, blank=0, reduction="none"
    )
    _fidelity(r, plain)
    # Mean reduction (torch divides each loss by its target length).
    r_mean = F.ctc_loss(logp, targets, input_lengths, target_lengths, blank=0)
    ref_mean = (ref0 / 3 + ref1 / 2) / 2
    got = _mp(r_mean)[0]
    assert abs(float((got - ref_mean) / ref_mean)) <= 2.0**-90
