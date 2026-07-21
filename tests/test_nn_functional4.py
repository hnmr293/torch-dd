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
    _fidelity(r, F.scaled_dot_product_attention(q.hi, k.hi, v.hi, attn_mask=mask))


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


def test_sdpa_masked_rows(device):
    # 異常系: a fully-masked query row. torch's math backend applies
    # safe_softmax, which yields an all-zero attention output for a row with
    # no attended keys; the DD path must produce the same finite result
    # (not nan from a 0/0 softmax). Two masking styles reach this state:
    # a bool mask row that is all-False, and an additive float mask row of
    # all -inf.
    q = _leaf((1, 1, 3, 4), 460, device)
    k = _leaf((1, 1, 5, 4), 461, device)
    v = _leaf((1, 1, 5, 4), 462, device)

    bool_mask = torch.ones(3, 5, dtype=torch.bool, device=device)
    bool_mask[1] = False  # query row 1 attends to nothing
    r = F.scaled_dot_product_attention(q, k, v, attn_mask=bool_mask)
    ref = F.scaled_dot_product_attention(q.hi, k.hi, v.hi, attn_mask=bool_mask)
    assert isinstance(r, DDTensor)
    # The fully-masked row of the plain reference is the mathematically
    # correct target (safe_softmax -> zeros). Compare the whole tensor,
    # NaN-for-NaN, so a divergence on the masked row surfaces here.
    # NOTE(triage): _sdpa_math uses mathfn.softmax, not _safe_softmax, so the
    # masked row can come out nan instead of matching torch's zeros.
    both_nan = torch.isnan(r.hi) & torch.isnan(ref)
    denom = ref.abs().clamp(min=1.0)
    assert (both_nan | ((r.hi - ref).abs() / denom <= 1e-12)).all()

    float_mask = torch.zeros(3, 5, dtype=torch.float64, device=device)
    float_mask[2] = float("-inf")  # additive -inf row -> fully masked
    r = F.scaled_dot_product_attention(q, k, v, attn_mask=float_mask)
    ref = F.scaled_dot_product_attention(q.hi, k.hi, v.hi, attn_mask=float_mask)
    both_nan = torch.isnan(r.hi) & torch.isnan(ref)
    denom = ref.abs().clamp(min=1.0)
    assert (both_nan | ((r.hi - ref).abs() / denom <= 1e-12)).all()


def test_sdpa_additive_mask_dd_precision(device):
    # 正常系 + 境界値: a partially-masked additive float mask (finite bias on
    # some entries, -inf on others). Verified against an independent mpmath
    # softmax-attention reference that mirrors torch's scale and adds the
    # mask before softmax. Rows keep at least one finite (unmasked) entry.
    q = _leaf((1, 1, 2, 3), 463, device)
    k = _leaf((1, 1, 4, 3), 464, device)
    v = _leaf((1, 1, 4, 3), 465, device)
    mask = torch.tensor(
        [[0.25, float("-inf"), -0.5, 0.0], [0.0, 0.5, float("-inf"), -1.0]],
        dtype=torch.float64,
        device=device,
    )
    r = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    qm, km, vm = _mp(q), _mp(k), _mp(v)
    ninf = mpmath.mpf("-inf")
    mm = [[mpmath.mpf(float(mask[i, j])) for j in range(4)] for i in range(2)]

    def build(score_fn):
        # score_fn(i, j) returns the pre-mask, pre-softmax score in mpf.
        out = []
        for i in range(2):
            scores = [score_fn(i, j) + mm[i][j] for j in range(4)]
            finite = [s for s in scores if s != ninf]
            m = max(finite)
            es = [mpmath.mpf(0) if s == ninf else mpmath.exp(s - m) for s in scores]
            tot = sum(es, mpmath.mpf(0))
            for d in range(3):
                out.append(sum(es[j] * vm[j * 3 + d] for j in range(4)) / tot)
        return out

    # Unsplit scale (CPU math backend) vs. split sqrt(scale) on q and k
    # (torch's math decomposition on the CUDA route); accept either.
    scale = mpmath.mpf(1.0 / math.sqrt(3))
    c = mpmath.mpf(math.sqrt(1.0 / math.sqrt(3)))
    refs = build(
        lambda i, j: sum(qm[i * 3 + d] * km[j * 3 + d] for d in range(3)) * scale
    )
    refs_split = build(
        lambda i, j: sum((qm[i * 3 + d] * c) * (km[j * 3 + d] * c) for d in range(3))
    )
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
        q,
        k,
        v,
        e,
        nh,
        w_in,
        b_in,
        None,
        None,
        False,
        0.0,
        w_out,
        b_out,
        need_weights=True,
    )
    ref, ref_w = F.multi_head_attention_forward(
        q.hi,
        k.hi,
        v.hi,
        e,
        nh,
        w_in.hi,
        b_in.hi,
        None,
        None,
        False,
        0.0,
        w_out.hi,
        b_out.hi,
        need_weights=True,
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


def test_interpolate_boundary(device):
    # 境界値: identity resampling (same size) and a spatial size of 1 in the
    # input. Both must return a DDTensor whose hi matches plain torch, and
    # identity resampling must reproduce the input exactly (a lossless map).
    x1 = _leaf((1, 2, 5), 424, device)
    # Identity request: size == input size. For nearest / align_corners=True
    # linear this is an exact copy; verify the full DD value is unchanged.
    for kw in (
        dict(size=5, mode="nearest"),
        dict(size=5, mode="linear", align_corners=True),
    ):
        r = F.interpolate(x1, **kw)
        _fidelity(r, F.interpolate(x1.hi, **kw))
        for got, orig in zip(_mp(r), _mp(x1)):
            assert got == orig
    # linear align_corners=False at equal size: the DD contraction reuses
    # ATen's own f64 weight matrix (probed from the plain op), so the DD
    # value cannot exceed float64 fidelity to it. Whether that matrix is an
    # exact identity depends on ATen's scale representation, so assert only
    # fidelity here rather than a bit-exact copy.
    r = F.interpolate(x1, size=5, mode="linear", align_corners=False)
    _fidelity(r, F.interpolate(x1.hi, size=5, mode="linear", align_corners=False))

    # Spatial size 1 upsampled: every output pixel copies the single input
    # pixel (nearest and, with align_corners=True, linear are well-defined).
    xs = _leaf((1, 3, 1), 425, device)
    for kw in (
        dict(size=4, mode="nearest"),
        dict(size=4, mode="linear", align_corners=True),
    ):
        r = F.interpolate(xs, **kw)
        _fidelity(r, F.interpolate(xs.hi, **kw))
        assert isinstance(r, DDTensor) and r.shape == (1, 3, 4)

    # 2-D size-1 input, bilinear (align_corners=True broadcasts the pixel).
    xs2 = _leaf((1, 2, 1, 1), 426, device)
    r = F.interpolate(xs2, size=(3, 3), mode="bilinear", align_corners=True)
    _fidelity(
        r, F.interpolate(xs2.hi, size=(3, 3), mode="bilinear", align_corners=True)
    )
    # Every output copies the one input pixel; the DD value must be exact.
    xm = _mp(xs2)
    for c in range(2):
        for got in _mp(r)[c * 9 : (c + 1) * 9]:
            assert got == xm[c]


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


def _gs_unnormalize(coord, size, align_corners):
    # Mirror ATen's grid_sampler_unnormalize in exact mpmath arithmetic.
    coord = mpmath.mpf(coord)
    size = mpmath.mpf(size)
    if align_corners:
        return (coord + 1) / 2 * (size - 1)
    return ((coord + 1) * size - 1) / 2


def _gs_reflect(x, twice_low, twice_high):
    twice_low = mpmath.mpf(twice_low)
    twice_high = mpmath.mpf(twice_high)
    if twice_low == twice_high:
        return mpmath.mpf(0)
    mn = twice_low / 2
    span = (twice_high - twice_low) / 2
    xa = abs(x - mn)
    extra = xa - mpmath.floor(xa / span) * span  # fmod(xa, span)
    flips = int(mpmath.floor(xa / span))
    if flips % 2 == 0:
        return extra + mn
    return span - extra + mn


def _gs_coord(coord, size, padding_mode, align_corners):
    x = _gs_unnormalize(coord, size, align_corners)
    if padding_mode == "border":
        x = min(max(x, mpmath.mpf(0)), mpmath.mpf(size - 1))
    elif padding_mode == "reflection":
        if align_corners:
            x = _gs_reflect(x, 0.0, 2.0 * (size - 1))
        else:
            x = _gs_reflect(x, -1.0, 2.0 * size - 1.0)
        x = min(max(x, mpmath.mpf(0)), mpmath.mpf(size - 1))
    return x


def _gs_bilinear_ref(xm, H, W, gx, gy, padding_mode, align_corners):
    # xm is a flat (H*W) list of mpf pixels for one channel.
    cx = _gs_coord(gx, W, padding_mode, align_corners)
    cy = _gs_coord(gy, H, padding_mode, align_corners)
    x0 = int(mpmath.floor(cx))
    y0 = int(mpmath.floor(cy))
    lx = cx - x0
    ly = cy - y0
    acc = mpmath.mpf(0)
    for dy in (0, 1):
        for dx in (0, 1):
            xi, yi = x0 + dx, y0 + dy
            if 0 <= xi < W and 0 <= yi < H:
                wx = lx if dx else 1 - lx
                wy = ly if dy else 1 - ly
                acc += wy * wx * xm[yi * W + xi]
    return acc


def test_grid_sample_boundary(device):
    # 境界値: coordinates chosen to land exactly on pixel centers, exactly on
    # the +-1 edges, and on the reflection-padding seams (which random grids
    # almost never hit). Bilinear values are checked against an independent
    # mpmath reference reproducing ATen's coordinate pipeline.
    H, W = 4, 4
    x = _leaf((1, 1, H, W), 470, device)
    xm = _mp(x)

    # Only exactly-representable normalized coordinates are used, so ATen's
    # f64 coordinate pipeline and the exact mpmath reference agree bit-for-
    # bit on floor/fraction (a value like 1/3 would let the two disagree on
    # which pixel is floored and break the DD-precision comparison).
    for align_corners in (True, False):
        # gx in {-1, -0.5, 0, 0.5, 1}: the +-1 edges land exactly on the
        # boundary pixels, the halves give clean fractional taps.
        coords_1d = (-1.0, -0.5, 0.0, 0.5, 1.0)
        centers = [(gx, gy) for gy in coords_1d for gx in coords_1d]
        grid = torch.tensor(
            [[[list(c) for c in centers]]], dtype=torch.float64, device=device
        )
        for pad in ("zeros", "border", "reflection"):
            r = F.grid_sample(
                x, grid, mode="bilinear", padding_mode=pad, align_corners=align_corners
            )
            _fidelity(
                r,
                F.grid_sample(
                    x.hi,
                    grid,
                    mode="bilinear",
                    padding_mode=pad,
                    align_corners=align_corners,
                ),
                tol=1e-11,
            )
            refs = [
                _gs_bilinear_ref(xm, H, W, gx, gy, pad, align_corners)
                for gx, gy in centers
            ]
            for got, ref in zip(_mp(r), refs):
                if ref == 0:
                    # Zero can arise from zeros-padding taps; DD must match
                    # exactly (a bit-clean 0) or to full relative precision.
                    assert abs(float(got - ref)) <= 2.0**-95
                else:
                    assert abs(float((got - ref) / ref)) <= 2.0**-95


def test_grid_sample_reflection_seam(device):
    # 境界値: reflection seams (the exact fold points at 0 and N-1 in pixel
    # space). Coordinates just beyond +-1 fold back onto the interior; verify
    # nearest and bilinear both match plain torch there.
    H, W = 3, 5
    x = _leaf((1, 2, H, W), 471, device)
    # Coordinates beyond [-1, 1] so reflection actually engages.
    seam = [-1.5, -1.0, -0.5, 1.0, 1.5]
    grid = torch.tensor(
        [[[[gx, gy] for gx in seam] for gy in seam[: len(seam)]]],
        dtype=torch.float64,
        device=device,
    )
    for mode in ("bilinear", "nearest"):
        for ac in (True, False):
            r = F.grid_sample(
                x, grid, mode=mode, padding_mode="reflection", align_corners=ac
            )
            _fidelity(
                r,
                F.grid_sample(
                    x.hi, grid, mode=mode, padding_mode="reflection", align_corners=ac
                ),
                tol=1e-11,
            )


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


def test_embedding_bag_padding_idx(device):
    # 異常系/境界値: padding_idx entries are dropped from every bag; mean mode
    # divides by the surviving count, and a bag that becomes empty after
    # dropping padding must yield an exact zero row.
    w = _leaf((6, 3), 442, device)
    wm = _mp(w)
    padding_idx = 2
    # bag 0: [1, 2, 4] -> drops the 2 -> {1, 4}
    # bag 1: [2, 2]    -> all padding -> empty (zeros)
    # bag 2: [0, 3, 2] -> drops the 2 -> {0, 3}
    idx = torch.tensor([1, 2, 4, 2, 2, 0, 3, 2], device=device)
    offsets = torch.tensor([0, 3, 5], device=device)
    kept = [[1, 4], [], [0, 3]]
    for mode in ("sum", "mean"):
        r = F.embedding_bag(idx, w, offsets, mode=mode, padding_idx=padding_idx)
        assert isinstance(r, DDTensor) and r.shape == (3, 3)
        refs = []
        for bag in kept:
            for d in range(3):
                vals = [wm[i * 3 + d] for i in bag]
                if not vals:
                    refs.append(mpmath.mpf(0))
                elif mode == "sum":
                    refs.append(sum(vals, mpmath.mpf(0)))
                else:
                    refs.append(sum(vals, mpmath.mpf(0)) / len(vals))
        for got, ref in zip(_mp(r), refs):
            if ref == 0:
                assert got == 0
            else:
                assert abs(float((got - ref) / ref)) <= 2.0**-94


def test_embedding_bag_include_last_offset(device):
    # 境界値: include_last_offset treats the final offset as the end sentinel,
    # so N bags come from N+1 offsets. The last listed slice is a trailing
    # empty bag here, which must be an exact zero row.
    w = _leaf((8, 2), 443, device)
    wm = _mp(w)
    idx = torch.tensor([5, 1, 3, 7], device=device)
    # 3 bags: [5,1], [3,7], [] ; offsets has an extra terminal entry (4).
    offsets = torch.tensor([0, 2, 4, 4], device=device)
    bags = [[5, 1], [3, 7], []]
    r = F.embedding_bag(idx, w, offsets, mode="sum", include_last_offset=True)
    assert isinstance(r, DDTensor) and r.shape == (3, 2)
    refs = []
    for bag in bags:
        for d in range(2):
            vals = [wm[i * 2 + d] for i in bag]
            refs.append(sum(vals, mpmath.mpf(0)) if vals else mpmath.mpf(0))
    for got, ref in zip(_mp(r), refs):
        if ref == 0:
            assert got == 0
        else:
            assert abs(float((got - ref) / ref)) <= 2.0**-94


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
        return [[lm[(t * N + n) * C + c] for c in range(C)] for t in range(upto)]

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


def test_ctc_loss_infeasible(device):
    # 異常系: a target that cannot align to the input. Feasibility of CTC
    # requires T >= L + (number of adjacent repeats in the target); here
    # T=2 < L=3, so NO alignment exists and the negative-log-likelihood is
    # +inf. The mpmath forward reference reaches the same conclusion (the
    # final alpha states stay -inf, so -logsumexp = +inf).
    T, C, N = 2, 4, 1
    x = _leaf((T, N, C), 452, device)
    logp = F.log_softmax(x, dim=2)
    targets = torch.tensor([[1, 2, 3]], device=device)
    input_lengths = torch.tensor([T], device=device)
    target_lengths = torch.tensor([3], device=device)
    r = F.ctc_loss(
        logp, targets, input_lengths, target_lengths, blank=0, reduction="none"
    )
    assert isinstance(r, DDTensor) and r.shape == (1,)
    lm = _mp(logp)
    sample = [[lm[(t * N) * C + c] for c in range(C)] for t in range(T)]
    ref = _ctc_ref(sample, [1, 2, 3])
    assert ref == mpmath.mpf("inf")
    assert math.isinf(float(r.hi.item())) and float(r.hi.item()) > 0
    # Fidelity: plain torch also yields +inf here.
    plain = F.ctc_loss(
        logp.hi, targets, input_lengths, target_lengths, blank=0, reduction="none"
    )
    assert math.isinf(float(plain.item())) and float(plain.item()) > 0
    # zero_infinity=True clamps the infinite loss to an exact 0.
    r0 = F.ctc_loss(
        logp,
        targets,
        input_lengths,
        target_lengths,
        blank=0,
        reduction="none",
        zero_infinity=True,
    )
    assert isinstance(r0, DDTensor)
    for got in _mp(r0):
        assert got == 0


def test_ctc_loss_empty_target(device):
    # 境界値: an empty target (target_length 0). The only valid path is the
    # all-blank path, so the loss is -sum_t log p(blank at t). Verified
    # against the mpmath reference and plain torch. Uses the concatenated
    # target form (a length-0 concatenation) that F.ctc_loss accepts.
    T, C, N = 4, 3, 2
    x = _leaf((T, N, C), 453, device)
    logp = F.log_softmax(x, dim=2)
    # Sample 0: empty target. Sample 1: [2] (one label) as a non-trivial
    # partner so the batch mixes an empty and a non-empty target.
    targets = torch.tensor([2], device=device)  # concatenated: only sample 1
    input_lengths = torch.tensor([T, T], device=device)
    target_lengths = torch.tensor([0, 1], device=device)
    r = F.ctc_loss(
        logp, targets, input_lengths, target_lengths, blank=0, reduction="none"
    )
    assert isinstance(r, DDTensor) and r.shape == (2,)
    lm = _mp(logp)

    def sample_logp(n):
        return [[lm[(t * N + n) * C + c] for c in range(C)] for t in range(T)]

    ref0 = _ctc_ref(sample_logp(0), [])  # -sum_t logp[t][blank]
    ref1 = _ctc_ref(sample_logp(1), [2])
    # Independent closed form for the empty target: sum of blank log-probs.
    ref0_direct = -sum((sample_logp(0)[t][0] for t in range(T)), mpmath.mpf(0))
    assert abs(float((ref0 - ref0_direct) / ref0_direct)) <= 2.0**-100
    for got, ref in zip(_mp(r), [ref0, ref1]):
        assert abs(float((got - ref) / ref)) <= 2.0**-90
    plain = F.ctc_loss(
        logp.hi, targets, input_lengths, target_lengths, blank=0, reduction="none"
    )
    _fidelity(r, plain)


# ------------------------------------------------------------- dtype semantics


def test_dtype_semantics(device):
    # 異常系: torch dtype semantics on 4b-3 results.
    # (1) Requesting a non-float64 dtype leaves DD precision: a plain tensor
    #     of that dtype comes back (hi rounded), not a DDTensor.
    # (2) Mixing an incompatible sub-f64 float operand must raise (silent
    #     precision loss is refused); an integer operand promotes exactly.
    x2 = _leaf((1, 2, 4, 4), 480, device)
    grid = torch.zeros(1, 2, 2, 2, dtype=torch.float64, device=device)
    r = F.grid_sample(x2, grid, mode="bilinear", align_corners=True)
    assert isinstance(r, DDTensor)
    f32 = r.to(torch.float32)
    assert type(f32) is torch.Tensor and f32.dtype == torch.float32
    assert (f32 == r.hi.to(torch.float32)).all()

    # interpolate result -> non-f64 dtype request drops to a plain tensor.
    up = F.interpolate(x2, size=(6, 6), mode="bilinear", align_corners=False)
    assert isinstance(up, DDTensor)
    assert type(up.to(torch.float16)) is torch.Tensor

    # Mixing a float32 tensor operand into a DD op is refused.
    w = _leaf((5, 3), 481, device)
    with pytest.raises(TypeError):
        w + torch.ones(3, dtype=torch.float32, device=device)
    # An integer operand promotes exactly (no precision loss).
    r_int = w + torch.ones(3, dtype=torch.int64, device=device)
    assert isinstance(r_int, DDTensor)
    for got, base in zip(_mp(r_int), _mp(w)):
        assert got == base + 1
