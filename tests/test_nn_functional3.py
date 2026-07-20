"""Forward tests for the 4b-2 pooling / convolution family."""

import mpmath
import pytest
import torch
import torch.nn.functional as F

import torch_dd as dd
from torch_dd import DDTensor

from helpers import dd_to_mp

mpmath.mp.prec = 256

TOL = 2.0**-92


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


def _grid(t):
    vals = _mp(t)
    return vals, list(t.shape)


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


def _conv2d_ref(x, w, b, shape_x, shape_w, stride, pad, dil, groups):
    n, cin, ih, iw = shape_x
    cout, cing, kh, kw = shape_w
    sh, sw = stride
    ph, pw = pad
    dh, dw = dil
    oh = (ih + 2 * ph - dh * (kh - 1) - 1) // sh + 1
    ow = (iw + 2 * pw - dw * (kw - 1) - 1) // sw + 1
    cout_g = cout // groups

    def xv(ni, c, y, xx):
        if 0 <= y < ih and 0 <= xx < iw:
            return x[((ni * cin + c) * ih + y) * iw + xx]
        return mpmath.mpf(0)

    refs = []
    for ni in range(n):
        for co in range(cout):
            g = co // cout_g
            for oy in range(oh):
                for ox in range(ow):
                    acc = b[co] if b is not None else mpmath.mpf(0)
                    for ci in range(cing):
                        c = g * cing + ci
                        for ky in range(kh):
                            for kx in range(kw):
                                acc += xv(
                                    ni, c, oy * sh - ph + ky * dh, ox * sw - pw + kx * dw
                                ) * w[((co * cing + ci) * kh + ky) * kw + kx]
                    refs.append(acc)
    return refs, (oh, ow)


def test_conv2d_variants(device):
    x = _leaf((2, 4, 5, 6), 300, device)
    w = _leaf((6, 4, 3, 3), 301, device)
    b = _leaf((6,), 302, device)
    r = F.conv2d(x, w, b, stride=2, padding=1, dilation=1)
    refs, _ = _conv2d_ref(
        _mp(x), _mp(w), _mp(b), (2, 4, 5, 6), (6, 4, 3, 3), (2, 2), (1, 1), (1, 1), 1
    )
    _assert_close(r, refs)
    # dilation + groups, no bias
    xg = _leaf((1, 4, 7, 7), 303, device)
    wg = _leaf((4, 2, 2, 2), 304, device)
    r = F.conv2d(xg, wg, None, stride=1, padding=0, dilation=2, groups=2)
    refs, _ = _conv2d_ref(
        _mp(xg), _mp(wg), None, (1, 4, 7, 7), (4, 2, 2, 2), (1, 1), (0, 0), (2, 2), 2
    )
    _assert_close(r, refs)


def test_conv1d_conv3d(device):
    x = _leaf((2, 3, 8), 305, device)
    w = _leaf((5, 3, 3), 306, device)
    b = _leaf((5,), 307, device)
    r = F.conv1d(x, w, b, stride=2, padding=1)
    xm, wm, bm = _mp(x), _mp(w), _mp(b)
    refs = []
    for n in range(2):
        for co in range(5):
            for o in range(4):
                acc = bm[co]
                for c in range(3):
                    for k in range(3):
                        pos = o * 2 - 1 + k
                        if 0 <= pos < 8:
                            acc += xm[(n * 3 + c) * 8 + pos] * wm[(co * 3 + c) * 3 + k]
                refs.append(acc)
    _assert_close(r, refs)

    x3 = _leaf((1, 2, 3, 4, 4), 308, device)
    w3 = _leaf((3, 2, 2, 2, 2), 309, device)
    r = F.conv3d(x3, w3, None)
    xm, wm = _mp(x3), _mp(w3)
    refs = []
    for co in range(3):
        for od in range(2):
            for oy in range(3):
                for ox in range(3):
                    acc = mpmath.mpf(0)
                    for c in range(2):
                        for kd in range(2):
                            for ky in range(2):
                                for kx in range(2):
                                    xi = ((c * 3 + od + kd) * 4 + oy + ky) * 4 + ox + kx
                                    wi = (((co * 2 + c) * 2 + kd) * 2 + ky) * 2 + kx
                                    acc += xm[xi] * wm[wi]
                    refs.append(acc)
    _assert_close(r, refs)


def test_conv_transpose2d(device):
    x = _leaf((1, 3, 4, 4), 310, device)
    w = _leaf((3, 2, 3, 3), 311, device)  # (Cin, Cout, kh, kw)
    b = _leaf((2,), 312, device)
    r = F.conv_transpose2d(x, w, b, stride=2, padding=1, output_padding=1)
    xm, wm, bm = _mp(x), _mp(w), _mp(b)
    oh = (4 - 1) * 2 - 2 * 1 + 3 + 1  # 8
    refs = []
    for co in range(2):
        for oy in range(oh):
            for ox in range(oh):
                acc = bm[co]
                for ci in range(3):
                    for ky in range(3):
                        for kx in range(3):
                            iy, r_y = divmod(oy + 1 - ky, 2)
                            ix, r_x = divmod(ox + 1 - kx, 2)
                            if r_y == 0 and r_x == 0 and 0 <= iy < 4 and 0 <= ix < 4:
                                acc += (
                                    xm[(ci * 4 + iy) * 4 + ix]
                                    * wm[((ci * 2 + co) * 3 + ky) * 3 + kx]
                                )
                refs.append(acc)
    _assert_close(r, refs)


def test_avg_pool(device):
    x = _leaf((1, 2, 6, 6), 320, device)
    r = F.avg_pool2d(x, 2)
    xm = _mp(x)
    refs = []
    for c in range(2):
        for oy in range(3):
            for ox in range(3):
                acc = mpmath.mpf(0)
                for ky in range(2):
                    for kx in range(2):
                        acc += xm[(c * 6 + oy * 2 + ky) * 6 + ox * 2 + kx]
                refs.append(acc / 4)
    _assert_close(r, refs)
    # padded window with count_include_pad both ways
    r_inc = F.avg_pool2d(x, 3, stride=3, padding=1, count_include_pad=True)
    r_exc = F.avg_pool2d(x, 3, stride=3, padding=1, count_include_pad=False)

    def ref_pad(include):
        out = []
        for c in range(2):
            for oy in range(2):
                for ox in range(2):
                    acc = mpmath.mpf(0)
                    cnt = 0
                    for ky in range(3):
                        for kx in range(3):
                            y = oy * 3 - 1 + ky
                            xx = ox * 3 - 1 + kx
                            if 0 <= y < 6 and 0 <= xx < 6:
                                acc += xm[(c * 6 + y) * 6 + xx]
                                cnt += 1
                    out.append(acc / (9 if include else cnt))
        return out

    _assert_close(r_inc, ref_pad(True))
    _assert_close(r_exc, ref_pad(False))

    x1 = _leaf((1, 2, 9), 321, device)
    r = F.avg_pool1d(x1, 3)
    xm1 = _mp(x1)
    refs = [
        sum(xm1[c * 9 + o * 3 + k] for k in range(3)) / 3
        for c in range(2)
        for o in range(3)
    ]
    _assert_close(r, refs)

    x3 = _leaf((1, 1, 4, 4, 4), 322, device)
    r = F.avg_pool3d(x3, 2)
    xm3 = _mp(x3)
    refs = []
    for od in range(2):
        for oy in range(2):
            for ox in range(2):
                acc = mpmath.mpf(0)
                for kd in range(2):
                    for ky in range(2):
                        for kx in range(2):
                            acc += xm3[((od * 2 + kd) * 4 + oy * 2 + ky) * 4 + ox * 2 + kx]
                refs.append(acc / 8)
    _assert_close(r, refs)


def test_adaptive_avg_pool(device):
    x = _leaf((1, 2, 7, 5), 323, device)
    r = F.adaptive_avg_pool2d(x, (3, 2))
    xm = _mp(x)
    refs = []
    for c in range(2):
        for oy in range(3):
            ys = (oy * 7) // 3
            ye = -(-((oy + 1) * 7) // 3)
            for ox in range(2):
                xs = (ox * 5) // 2
                xe = -(-((ox + 1) * 5) // 2)
                vals = [
                    xm[(c * 7 + y) * 5 + xx] for y in range(ys, ye) for xx in range(xs, xe)
                ]
                refs.append(sum(vals, mpmath.mpf(0)) / len(vals))
    _assert_close(r, refs)
    # Global pooling (1, 1) is the mean.
    r = F.adaptive_avg_pool2d(x, 1)
    refs = [
        sum(xm[c * 35 : (c + 1) * 35], mpmath.mpf(0)) / 35 for c in range(2)
    ]
    _assert_close(r, refs)


def test_max_pool(device):
    x = _leaf((1, 2, 6, 6), 324, device)
    r, idx = F.max_pool2d(x, 2, return_indices=True)
    xm = _mp(x)
    refs = []
    for c in range(2):
        for oy in range(3):
            for ox in range(3):
                refs.append(
                    max(
                        xm[(c * 6 + oy * 2 + ky) * 6 + ox * 2 + kx]
                        for ky in range(2)
                        for kx in range(2)
                    )
                )
    _assert_close(r, refs)
    # Indices must address the max element of each window (flat H*W).
    flat_hi = x.hi.reshape(1, 2, 36)
    gathered = torch.gather(flat_hi, 2, idx.reshape(1, 2, 9))
    assert (gathered.reshape(-1) == r.hi.reshape(-1)).all()

    x1 = _leaf((1, 2, 9), 325, device)
    r1 = F.max_pool1d(x1, 3)
    xm1 = _mp(x1)
    refs1 = [
        max(xm1[c * 9 + o * 3 + k] for k in range(3)) for c in range(2) for o in range(3)
    ]
    _assert_close(r1, refs1)

    x3 = _leaf((1, 1, 4, 4, 4), 326, device)
    r3 = F.max_pool3d(x3, 2)
    xm3 = _mp(x3)
    refs3 = []
    for od in range(2):
        for oy in range(2):
            for ox in range(2):
                refs3.append(
                    max(
                        xm3[((od * 2 + kd) * 4 + oy * 2 + ky) * 4 + ox * 2 + kx]
                        for kd in range(2)
                        for ky in range(2)
                        for kx in range(2)
                    )
                )
    _assert_close(r3, refs3)


def test_adaptive_and_fractional_max_pool(device):
    x = _leaf((1, 2, 7, 5), 327, device)
    r = F.adaptive_max_pool2d(x, (3, 2))
    xm = _mp(x)
    refs = []
    for c in range(2):
        for oy in range(3):
            ys = (oy * 7) // 3
            ye = -(-((oy + 1) * 7) // 3)
            for ox in range(2):
                xs = (ox * 5) // 2
                xe = -(-((ox + 1) * 5) // 2)
                refs.append(
                    max(
                        xm[(c * 7 + y) * 5 + xx]
                        for y in range(ys, ye)
                        for xx in range(xs, xe)
                    )
                )
    _assert_close(r, refs)

    # Fractional pooling delegates window selection to the plain kernel on
    # hi; verify the selected values match a plain-tensor reference run.
    xf = _leaf((1, 2, 8, 8), 328, device)
    samples = torch.rand(1, 2, 2, dtype=torch.float64, device=device)
    r = F.fractional_max_pool2d(xf, 2, output_size=(4, 4), _random_samples=samples)
    ref_vals, ref_idx = torch.ops.aten.fractional_max_pool2d(
        xf.hi, [2, 2], [4, 4], samples
    )
    assert (r.hi == ref_vals).all()


def test_lp_pool_and_lrn(device):
    x = _leaf((1, 2, 8), 330, device, 0.2, 2.0)
    r = F.lp_pool1d(x, 2.0, 4)
    xm = _mp(x)
    refs = []
    for c in range(2):
        for o in range(2):
            acc = sum(xm[c * 8 + o * 4 + k] ** 2 for k in range(4))
            refs.append(mpmath.sqrt(acc))
    _assert_close(r, refs, 2.0**-88)

    xl = _leaf((1, 4, 5), 331, device, 0.2, 2.0)
    r = F.local_response_norm(xl, size=2, alpha=1e-4, beta=0.75, k=1.0)
    xm = _mp(xl)
    refs = []
    for c in range(4):
        for p in range(5):
            lo_c = max(0, c - 1)
            hi_c = min(4, c + 1)
            sq = sum(xm[cc * 5 + p] ** 2 for cc in range(lo_c, hi_c))
            div = (1 + mpmath.mpf(1e-4) / 2 * sq) ** mpmath.mpf(0.75)
            refs.append(xm[c * 5 + p] / div)
    _assert_close(r, refs, 2.0**-88)


def test_conv_tbc(device):
    x = _leaf((6, 2, 3), 332, device)  # (T, B, Cin)
    w = _leaf((3, 3, 4), 333, device)  # (k, Cin, Cout)
    b = _leaf((4,), 334, device)
    r = F.conv_tbc(x, w, b, pad=1)
    xm, wm, bm = _mp(x), _mp(w), _mp(b)
    refs = []
    for t in range(6):
        for n in range(2):
            for co in range(4):
                acc = bm[co]
                for k in range(3):
                    src = t - 1 + k
                    if 0 <= src < 6:
                        for ci in range(3):
                            acc += xm[(src * 2 + n) * 3 + ci] * wm[(k * 3 + ci) * 4 + co]
                refs.append(acc)
    _assert_close(r, refs)


def _pool_out(in_sz, k, s, p, ceil_mode):
    if ceil_mode:
        out = -(-(in_sz + 2 * p - k) // s) + 1
        if (out - 1) * s >= in_sz + p:
            out -= 1
        return out
    return (in_sz + 2 * p - k) // s + 1


def test_avg_pool_ceil_mode(device):
    # 6/k3/s2: ceil adds a clipped trailing window; 3/k2/s2/p1 triggers the
    # "last window must start inside input+pad" reduction rule.
    for ih, iw, k, s, p in [(6, 6, 3, 2, 0), (3, 5, 2, 2, 1), (7, 4, 3, 3, 1)]:
        x = _leaf((1, 2, ih, iw), 340 + ih, device)
        xm = _mp(x)
        for include in (True, False):
            r = F.avg_pool2d(
                x, k, stride=s, padding=p, ceil_mode=True, count_include_pad=include
            )
            ref_shape = F.avg_pool2d(
                x.hi, k, stride=s, padding=p, ceil_mode=True, count_include_pad=include
            ).shape
            assert tuple(r.shape) == tuple(ref_shape)
            oh = _pool_out(ih, k, s, p, True)
            ow = _pool_out(iw, k, s, p, True)
            refs = []
            for c in range(2):
                for oy in range(oh):
                    for ox in range(ow):
                        ys, xs = oy * s - p, ox * s - p
                        # include_pad counts cells in [-p, in+p); the ceil
                        # overhang beyond in+p never counts.
                        cnt = 0
                        acc = mpmath.mpf(0)
                        for ky in range(k):
                            for kx in range(k):
                                y, xx = ys + ky, xs + kx
                                if include:
                                    if y < ih + p and xx < iw + p:
                                        cnt += 1
                                elif 0 <= y < ih and 0 <= xx < iw:
                                    cnt += 1
                                if 0 <= y < ih and 0 <= xx < iw:
                                    acc += xm[(c * ih + y) * iw + xx]
                        refs.append(acc / cnt)
            _assert_close(r, refs)


def test_max_pool_ceil_mode(device):
    for ih, iw, k, s, p in [(6, 6, 3, 2, 0), (3, 5, 2, 2, 1)]:
        x = _leaf((1, 2, ih, iw), 350 + ih, device)
        xm = _mp(x)
        r, idx = F.max_pool2d(
            x, k, stride=s, padding=p, ceil_mode=True, return_indices=True
        )
        ref_shape = F.max_pool2d(x.hi, k, stride=s, padding=p, ceil_mode=True).shape
        assert tuple(r.shape) == tuple(ref_shape)
        oh = _pool_out(ih, k, s, p, True)
        ow = _pool_out(iw, k, s, p, True)
        refs = []
        for c in range(2):
            for oy in range(oh):
                for ox in range(ow):
                    vals = [
                        xm[(c * ih + y) * iw + xx]
                        for ky in range(k)
                        for kx in range(k)
                        for y in [oy * s - p + ky]
                        for xx in [ox * s - p + kx]
                        if 0 <= y < ih and 0 <= xx < iw
                    ]
                    refs.append(max(vals))
        _assert_close(r, refs)
        flat_hi = x.hi.reshape(1, 2, ih * iw)
        gathered = torch.gather(flat_hi, 2, idx.reshape(1, 2, -1))
        assert (gathered.reshape(-1) == r.hi.reshape(-1)).all()


def test_avg_pool3d_ceil_and_1d(device):
    x3 = _leaf((1, 1, 5, 4, 4), 360, device)
    r = F.avg_pool3d(x3, 2, stride=2, ceil_mode=True)
    assert tuple(r.shape) == tuple(F.avg_pool3d(x3.hi, 2, stride=2, ceil_mode=True).shape)
    xm = _mp(x3)
    refs = []
    for od in range(3):
        for oy in range(2):
            for ox in range(2):
                vals = [
                    xm[((d * 4 + y) * 4 + xx)]
                    for kd in range(2)
                    for ky in range(2)
                    for kx in range(2)
                    for d in [od * 2 + kd]
                    for y in [oy * 2 + ky]
                    for xx in [ox * 2 + kx]
                    if d < 5 and y < 4 and xx < 4
                ]
                refs.append(sum(vals, mpmath.mpf(0)) / len(vals))
    _assert_close(r, refs)
    x1 = _leaf((1, 2, 7), 361, device)
    r = F.max_pool1d(x1, 3, stride=2, ceil_mode=True)
    xm1 = _mp(x1)
    refs = []
    for c in range(2):
        for o in range(_pool_out(7, 3, 2, 0, True)):
            refs.append(max(xm1[c * 7 + o * 2 + kk] for kk in range(3) if o * 2 + kk < 7))
    _assert_close(r, refs)


def test_alpha_and_rounding_modes(device):
    x = _leaf((16,), 370, device)
    y = _leaf((16,), 371, device)
    xm, ym = _mp(x), _mp(y)
    r = torch.add(x, y, alpha=2.5)
    _assert_close(r, [a + mpmath.mpf(2.5) * b for a, b in zip(xm, ym)])
    r = torch.sub(x, y, alpha=0.5)
    _assert_close(r, [a - mpmath.mpf(0.5) * b for a, b in zip(xm, ym)])

    a = _leaf((16,), 372, device, -20.0, 20.0)
    b = _leaf((16,), 373, device, 0.5, 3.0)
    am, bm = _mp(a), _mp(b)
    r = torch.div(a, b, rounding_mode="floor")
    refs = [mpmath.floor(u / v) for u, v in zip(am, bm)]
    for got, ref in zip(_mp(r), refs):
        assert got == ref
    r = torch.div(a, b, rounding_mode="trunc")
    refs = [
        mpmath.floor(u / v) if u / v >= 0 else mpmath.ceil(u / v)
        for u, v in zip(am, bm)
    ]
    for got, ref in zip(_mp(r), refs):
        assert got == ref


def test_floor_ceil_trunc_round(device):
    # Values whose lo component decides the result: hi is an exact integer
    # or half-integer and lo pushes across the boundary.
    hi = torch.tensor([2.0, 2.0, -3.0, 2.5, 3.5, -2.5, 1.3, -1.7],
                      dtype=torch.float64, device=device)
    lo = torch.tensor([2e-20, -2e-20, -1e-20, 1e-20, -1e-20, -1e-20, 0.0, 0.0],
                      dtype=torch.float64, device=device)
    x = DDTensor(hi, lo)
    xm = _mp(x)
    for fn, ref_fn in [
        (torch.floor, mpmath.floor),
        (torch.ceil, mpmath.ceil),
        (torch.trunc, lambda v: mpmath.floor(v) if v >= 0 else mpmath.ceil(v)),
    ]:
        r = fn(x)
        for got, v in zip(_mp(r), xm):
            assert got == ref_fn(v), (fn, float(v))
    # round: half-to-even on the TRUE dd value.
    r = torch.round(x)
    expected = [2, 2, -3, 3, 3, -3, 1, -2]
    for got, e in zip(_mp(r), expected):
        assert got == e
