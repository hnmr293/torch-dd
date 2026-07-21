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
                                acc += (
                                    xv(
                                        ni,
                                        c,
                                        oy * sh - ph + ky * dh,
                                        ox * sw - pw + kx * dw,
                                    )
                                    * w[((co * cing + ci) * kh + ky) * kw + kx]
                                )
                    refs.append(acc)
    return refs, (oh, ow)


def test_conv2d_variants(device):
    # 正常系: strided + padded conv with bias.
    x = _leaf((2, 4, 5, 6), 300, device)
    w = _leaf((6, 4, 3, 3), 301, device)
    b = _leaf((6,), 302, device)
    r = F.conv2d(x, w, b, stride=2, padding=1, dilation=1)
    refs, _ = _conv2d_ref(
        _mp(x), _mp(w), _mp(b), (2, 4, 5, 6), (6, 4, 3, 3), (2, 2), (1, 1), (1, 1), 1
    )
    _assert_close(r, refs)
    # 正常系: dilation + groups, no bias.
    xg = _leaf((1, 4, 7, 7), 303, device)
    wg = _leaf((4, 2, 2, 2), 304, device)
    r = F.conv2d(xg, wg, None, stride=1, padding=0, dilation=2, groups=2)
    refs, _ = _conv2d_ref(
        _mp(xg), _mp(wg), None, (1, 4, 7, 7), (4, 2, 2, 2), (1, 1), (0, 0), (2, 2), 2
    )
    _assert_close(r, refs)


def test_conv2d_asymmetric(device):
    # 境界値: every spatial parameter differs between the two axes, the kernel
    # is non-square, and padding pushes windows partly out of bounds. Derives
    # each output cell from the general reference.
    x = _leaf((2, 6, 7, 9), 3100, device)
    w = _leaf((4, 3, 2, 4), 3101, device)  # kh=2, kw=4, cin_g=3 -> groups=2
    b = _leaf((4,), 3102, device)
    r = F.conv2d(x, w, b, stride=(2, 3), padding=(1, 2), dilation=(2, 1), groups=2)
    refs, (oh, ow) = _conv2d_ref(
        _mp(x), _mp(w), _mp(b), (2, 6, 7, 9), (4, 3, 2, 4), (2, 3), (1, 2), (2, 1), 2
    )
    assert tuple(r.shape) == (2, 4, oh, ow)
    _assert_close(r, refs)

    # 異常系: cout > cin (channel expansion) with groups=cin, a 1x1 kernel that
    # degenerates the spatial reduction to a per-pixel weighting.
    xd = _leaf((1, 2, 4, 5), 3103, device)
    wd = _leaf((6, 1, 1, 1), 3104, device)  # groups=2, cout_g=3
    r = F.conv2d(xd, wd, None, groups=2)
    refs, (oh, ow) = _conv2d_ref(
        _mp(xd), _mp(wd), None, (1, 2, 4, 5), (6, 1, 1, 1), (1, 1), (0, 0), (1, 1), 2
    )
    assert tuple(r.shape) == (1, 6, oh, ow)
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

    # 境界値: conv1d with dilation, groups, and padding equal to the kernel
    # radius; verify the derived output length and every tap.
    xd = _leaf((1, 4, 6), 3050, device)
    wd = _leaf((6, 2, 3), 3051, device)  # groups=2, cout_g=3, dilation stretches k
    bd = _leaf((6,), 3052, device)
    r = F.conv1d(xd, wd, bd, stride=2, padding=2, dilation=2, groups=2)
    xm, wm, bm = _mp(xd), _mp(wd), _mp(bd)
    k_eff = 2 * (3 - 1) + 1
    olen = (6 + 2 * 2 - k_eff) // 2 + 1
    assert tuple(r.shape) == (1, 6, olen)
    refs = []
    for co in range(6):
        g = co // 3
        for o in range(olen):
            acc = bm[co]
            for ci in range(2):
                c = g * 2 + ci
                for k in range(3):
                    pos = o * 2 - 2 + k * 2
                    if 0 <= pos < 6:
                        acc += xm[c * 6 + pos] * wm[(co * 2 + ci) * 3 + k]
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

    # 境界値: conv3d with asymmetric stride/padding and a bias; padding on the
    # depth axis makes the first/last depth window read zeros.
    x3b = _leaf((1, 1, 4, 5, 3), 3080, device)
    w3b = _leaf((2, 1, 2, 3, 2), 3081, device)
    b3b = _leaf((2,), 3082, device)
    r = F.conv3d(x3b, w3b, b3b, stride=(2, 1, 1), padding=(1, 1, 0))
    xm, wm, bm = _mp(x3b), _mp(w3b), _mp(b3b)
    od_n = (4 + 2 * 1 - 2) // 2 + 1
    oy_n = (5 + 2 * 1 - 3) // 1 + 1
    ox_n = (3 + 2 * 0 - 2) // 1 + 1
    assert tuple(r.shape) == (1, 2, od_n, oy_n, ox_n)
    refs = []
    for co in range(2):
        for od in range(od_n):
            for oy in range(oy_n):
                for ox in range(ox_n):
                    acc = bm[co]
                    for kd in range(2):
                        for ky in range(3):
                            for kx in range(2):
                                d = od * 2 - 1 + kd
                                y = oy * 1 - 1 + ky
                                xx = ox * 1 - 0 + kx
                                if 0 <= d < 4 and 0 <= y < 5 and 0 <= xx < 3:
                                    xi = (d * 5 + y) * 3 + xx
                                    wi = ((co * 2 + kd) * 3 + ky) * 2 + kx
                                    acc += xm[xi] * wm[wi]
                    refs.append(acc)
    _assert_close(r, refs)


def _conv_transpose_ref(x, w, b, shape_x, shape_w, stride, pad, out_pad, dil, groups):
    """Reference for N-D transposed convolution (spatial dims arbitrary).

    Uses the gather form: out[co, o] = sum over (ci, k) of x[ci, i] * w[ci, co_g, k]
    where o = i*stride - pad + k*dil and every spatial axis must land exactly.
    """
    n = shape_x[0]
    cin = shape_x[1]
    in_sp = shape_x[2:]
    cin_w, cout_g = shape_w[0], shape_w[1]
    ksz = shape_w[2:]
    nd = len(in_sp)
    cout = cout_g * groups
    cin_g = cin // groups
    out_sp = [
        (in_sp[i] - 1) * stride[i] - 2 * pad[i] + dil[i] * (ksz[i] - 1) + 1 + out_pad[i]
        for i in range(nd)
    ]

    def x_at(ni, c, coord):
        idx = ni * cin + c
        for a in range(nd):
            idx = idx * in_sp[a] + coord[a]
        return x[idx]

    import itertools

    refs = []
    for ni in range(n):
        for co in range(cout):
            g = co // cout_g
            co_g = co % cout_g
            for ocoord in itertools.product(*[range(o) for o in out_sp]):
                acc = b[co] if b is not None else mpmath.mpf(0)
                for ci in range(cin_g):
                    c = g * cin_g + ci
                    for kcoord in itertools.product(*[range(k) for k in ksz]):
                        icoord = []
                        ok = True
                        for a in range(nd):
                            num = ocoord[a] + pad[a] - kcoord[a] * dil[a]
                            q, rmd = divmod(num, stride[a])
                            if rmd != 0 or not (0 <= q < in_sp[a]):
                                ok = False
                                break
                            icoord.append(q)
                        if not ok:
                            continue
                        widx = c * cout_g + co_g
                        for a in range(nd):
                            widx = widx * ksz[a] + kcoord[a]
                        acc += x_at(ni, c, icoord) * w[widx]
                refs.append(acc)
    return refs, tuple(out_sp)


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


def test_conv_transpose_asymmetric_and_groups(device):
    # 境界値: transposed conv with asymmetric stride/pad/dilation/output_padding
    # and a non-square kernel. output_padding only extends the far edge and must
    # never introduce a real input tap there.
    x = _leaf((1, 2, 4, 3), 3110, device)
    w = _leaf((2, 3, 2, 4), 3111, device)  # (Cin, Cout_g, kh, kw)
    b = _leaf((3,), 3112, device)
    r = F.conv_transpose2d(
        x, w, b, stride=(2, 1), padding=(1, 2), output_padding=(1, 0), dilation=(1, 2)
    )
    refs, out_sp = _conv_transpose_ref(
        _mp(x),
        _mp(w),
        _mp(b),
        (1, 2, 4, 3),
        (2, 3, 2, 4),
        (2, 1),
        (1, 2),
        (1, 0),
        (1, 2),
        1,
    )
    assert tuple(r.shape) == (1, 3, *out_sp)
    _assert_close(r, refs)

    # 異常系: grouped transposed conv, no bias. Cin split across groups, each
    # group producing its own Cout_g output channels.
    xg = _leaf((1, 4, 3, 3), 3113, device)
    wg = _leaf((4, 2, 3, 3), 3114, device)  # groups=2 -> cout = 2*2 = 4
    r = F.conv_transpose2d(xg, wg, None, stride=2, groups=2)
    refs, out_sp = _conv_transpose_ref(
        _mp(xg),
        _mp(wg),
        None,
        (1, 4, 3, 3),
        (4, 2, 3, 3),
        (2, 2),
        (0, 0),
        (0, 0),
        (1, 1),
        2,
    )
    assert tuple(r.shape) == (1, 4, *out_sp)
    _assert_close(r, refs)


def test_conv_transpose1d_3d(device):
    # 正常系: 1-D transposed conv with stride and padding.
    x = _leaf((1, 2, 5), 3120, device)
    w = _leaf((2, 3, 3), 3121, device)  # (Cin, Cout, k)
    b = _leaf((3,), 3122, device)
    r = F.conv_transpose1d(x, w, b, stride=2, padding=1)
    refs, out_sp = _conv_transpose_ref(
        _mp(x),
        _mp(w),
        _mp(b),
        (1, 2, 5),
        (2, 3, 3),
        (2,),
        (1,),
        (0,),
        (1,),
        1,
    )
    assert tuple(r.shape) == (1, 3, *out_sp)
    _assert_close(r, refs)

    # 境界値: 3-D transposed conv with output_padding on one axis only.
    x3 = _leaf((1, 2, 3, 3, 2), 3123, device)
    w3 = _leaf((2, 1, 2, 2, 3), 3124, device)  # (Cin, Cout, kd, kh, kw)
    r = F.conv_transpose3d(x3, w3, None, stride=(2, 1, 2), output_padding=(1, 0, 0))
    refs, out_sp = _conv_transpose_ref(
        _mp(x3),
        _mp(w3),
        None,
        (1, 2, 3, 3, 2),
        (2, 1, 2, 2, 3),
        (2, 1, 2),
        (0, 0, 0),
        (1, 0, 0),
        (1, 1, 1),
        1,
    )
    assert tuple(r.shape) == (1, 1, *out_sp)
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
                            acc += xm3[
                                ((od * 2 + kd) * 4 + oy * 2 + ky) * 4 + ox * 2 + kx
                            ]
                refs.append(acc / 8)
    _assert_close(r, refs)


def test_avg_pool_asymmetric_and_divisor(device):
    # 境界値: non-square kernel/stride/padding, count_include_pad both ways.
    x = _leaf((1, 2, 5, 7), 3200, device)
    xm = _mp(x)
    kh, kw, sh, sw, ph, pw = 3, 2, 2, 3, 1, 1
    oh = (5 + 2 * ph - kh) // sh + 1
    ow = (7 + 2 * pw - kw) // sw + 1
    for include in (True, False):
        r = F.avg_pool2d(
            x, (kh, kw), stride=(sh, sw), padding=(ph, pw), count_include_pad=include
        )
        assert tuple(r.shape) == (1, 2, oh, ow)
        refs = []
        for c in range(2):
            for oy in range(oh):
                for ox in range(ow):
                    acc = mpmath.mpf(0)
                    cnt = 0
                    for ky in range(kh):
                        for kx in range(kw):
                            y = oy * sh - ph + ky
                            xx = ox * sw - pw + kx
                            # Non-ceil padded avg: include counts the whole
                            # padded window (kh*kw), exclude counts real cells.
                            if 0 <= y < 5 and 0 <= xx < 7:
                                acc += xm[(c * 5 + y) * 7 + xx]
                                cnt += 1
                    refs.append(acc / ((kh * kw) if include else cnt))
        _assert_close(r, refs)

    # 異常系: divisor_override replaces the count entirely, even for padded
    # windows (padding still injects zeros into the numerator).
    r = F.avg_pool2d(x, 3, stride=3, padding=1, divisor_override=5)
    # Input (5, 7), k3/s3/p1: out is (2, 3), not square.
    do_h = (5 + 2 * 1 - 3) // 3 + 1
    do_w = (7 + 2 * 1 - 3) // 3 + 1
    refs = []
    for c in range(2):
        for oy in range(do_h):
            for ox in range(do_w):
                acc = mpmath.mpf(0)
                for ky in range(3):
                    for kx in range(3):
                        y = oy * 3 - 1 + ky
                        xx = ox * 3 - 1 + kx
                        if 0 <= y < 5 and 0 <= xx < 7:
                            acc += xm[(c * 5 + y) * 7 + xx]
                refs.append(acc / 5)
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
                    xm[(c * 7 + y) * 5 + xx]
                    for y in range(ys, ye)
                    for xx in range(xs, xe)
                ]
                refs.append(sum(vals, mpmath.mpf(0)) / len(vals))
    _assert_close(r, refs)
    # Global pooling (1, 1) is the mean.
    r = F.adaptive_avg_pool2d(x, 1)
    refs = [sum(xm[c * 35 : (c + 1) * 35], mpmath.mpf(0)) / 35 for c in range(2)]
    _assert_close(r, refs)

    # 境界値: output larger than a factor of the input so adaptive windows
    # overlap and vary in size (7 -> 4 gives windows of length 1 and 2).
    r = F.adaptive_avg_pool2d(x, (4, 5))
    refs = []
    for c in range(2):
        for oy in range(4):
            ys = (oy * 7) // 4
            ye = -(-((oy + 1) * 7) // 4)
            for ox in range(5):
                xs = (ox * 5) // 5
                xe = -(-((ox + 1) * 5) // 5)
                vals = [
                    xm[(c * 7 + y) * 5 + xx]
                    for y in range(ys, ye)
                    for xx in range(xs, xe)
                ]
                refs.append(sum(vals, mpmath.mpf(0)) / len(vals))
    _assert_close(r, refs)

    # 正常系: 1-D and 3-D adaptive average pooling.
    x1 = _leaf((1, 3, 8), 3230, device)
    r = F.adaptive_avg_pool1d(x1, 3)
    xm1 = _mp(x1)
    refs = []
    for c in range(3):
        for o in range(3):
            s = (o * 8) // 3
            e = -(-((o + 1) * 8) // 3)
            refs.append(
                sum((xm1[c * 8 + i] for i in range(s, e)), mpmath.mpf(0)) / (e - s)
            )
    _assert_close(r, refs)

    x3 = _leaf((1, 1, 4, 5, 6), 3231, device)
    r = F.adaptive_avg_pool3d(x3, (2, 2, 3))
    xm3 = _mp(x3)
    out = (2, 2, 3)
    in3 = (4, 5, 6)
    refs = []

    def bnd(o, out_n, in_n):
        return (o * in_n) // out_n, -(-((o + 1) * in_n) // out_n)

    for od in range(out[0]):
        ds, de = bnd(od, out[0], in3[0])
        for oy in range(out[1]):
            hs, he = bnd(oy, out[1], in3[1])
            for ox in range(out[2]):
                ws, we = bnd(ox, out[2], in3[2])
                vals = [
                    xm3[(d * 5 + y) * 6 + xx]
                    for d in range(ds, de)
                    for y in range(hs, he)
                    for xx in range(ws, we)
                ]
                refs.append(sum(vals, mpmath.mpf(0)) / len(vals))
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
        max(xm1[c * 9 + o * 3 + k] for k in range(3))
        for c in range(2)
        for o in range(3)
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


def test_max_pool_padding_dilation(device):
    # 境界値: padded max_pool. The -inf pad fill must never win, so every
    # window overlaps at least one real cell here. Indices address the true
    # max in the flat H*W input plane.
    x = _leaf((1, 2, 5, 5), 3240, device)
    xm = _mp(x)
    kh, kw, sh, sw, ph, pw = 3, 3, 2, 2, 1, 1
    oh = (5 + 2 * ph - kh) // sh + 1
    ow = (5 + 2 * pw - kw) // sw + 1
    r, idx = F.max_pool2d(
        x, (kh, kw), stride=(sh, sw), padding=(ph, pw), return_indices=True
    )
    assert tuple(r.shape) == (1, 2, oh, ow)
    refs = []
    for c in range(2):
        for oy in range(oh):
            for ox in range(ow):
                vals = [
                    xm[(c * 5 + y) * 5 + xx]
                    for ky in range(kh)
                    for kx in range(kw)
                    for y in [oy * sh - ph + ky]
                    for xx in [ox * sw - pw + kx]
                    if 0 <= y < 5 and 0 <= xx < 5
                ]
                refs.append(max(vals))
    _assert_close(r, refs)
    flat_hi = x.hi.reshape(1, 2, 25)
    gathered = torch.gather(flat_hi, 2, idx.reshape(1, 2, -1))
    assert (gathered.reshape(-1) == r.hi.reshape(-1)).all()

    # 境界値: dilation spreads the kernel so taps skip cells; index math must
    # still point at the dilated cell that holds the max.
    x1 = _leaf((1, 2, 9), 3241, device)
    xm1 = _mp(x1)
    k, s, d = 3, 1, 2
    k_eff = d * (k - 1) + 1
    olen = (9 - k_eff) // s + 1
    r1, idx1 = F.max_pool1d(x1, k, stride=s, dilation=d, return_indices=True)
    assert tuple(r1.shape) == (1, 2, olen)
    refs1 = []
    for c in range(2):
        for o in range(olen):
            refs1.append(max(xm1[c * 9 + o * s + kk * d] for kk in range(k)))
    _assert_close(r1, refs1)
    gathered = torch.gather(x1.hi.reshape(1, 2, 9), 2, idx1.reshape(1, 2, -1))
    assert (gathered.reshape(-1) == r1.hi.reshape(-1)).all()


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

    # 境界値: adaptive_max_pool2d also returns indices; verify they address the
    # true max cell in the flat input plane.
    r2, idx = F.adaptive_max_pool2d(x, (3, 2), return_indices=True)
    _assert_close(r2, refs)
    gathered = torch.gather(x.hi.reshape(1, 2, 35), 2, idx.reshape(1, 2, -1))
    assert (gathered.reshape(-1) == r2.hi.reshape(-1)).all()

    # 正常系: 1-D adaptive max pooling.
    x1 = _leaf((1, 3, 8), 3270, device)
    r1 = F.adaptive_max_pool1d(x1, 3)
    xm1 = _mp(x1)
    refs1 = []
    for c in range(3):
        for o in range(3):
            s = (o * 8) // 3
            e = -(-((o + 1) * 8) // 3)
            refs1.append(max(xm1[c * 8 + i] for i in range(s, e)))
    _assert_close(r1, refs1)

    # Fractional pooling delegates window selection to the plain kernel on
    # hi; verify the selected values match a plain-tensor reference run and
    # that the returned lo components come from those same cells.
    xf = _leaf((1, 2, 8, 8), 328, device)
    samples = torch.rand(1, 2, 2, dtype=torch.float64, device=device)
    r, idx = F.fractional_max_pool2d(
        xf, 2, output_size=(4, 4), _random_samples=samples, return_indices=True
    )
    ref_vals, ref_idx = torch.ops.aten.fractional_max_pool2d(
        xf.hi, [2, 2], [4, 4], samples
    )
    assert (r.hi == ref_vals).all()
    assert (idx == ref_idx).all()
    # lo must be gathered from the selected cells, so hi+lo reproduces the DD
    # value living at those input positions.
    lo_gather = torch.gather(xf.lo.reshape(1, 2, 64), 2, ref_idx.reshape(1, 2, 16))
    assert (r.lo.reshape(-1) == lo_gather.reshape(-1)).all()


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

    # 正常系: 2-D Lp pooling with a non-square kernel and stride. lp_pool uses
    # x.pow(p) (not |x|.pow(p)); positive inputs make the two agree, and p=2
    # keeps the reference an exact sqrt of a sum of squares.
    x2 = _leaf((1, 2, 4, 6), 3300, device, 0.2, 2.0)
    r2 = F.lp_pool2d(x2, 2.0, (2, 3), stride=(2, 3))
    xm2 = _mp(x2)
    refs2 = []
    for c in range(2):
        for oy in range(2):
            for ox in range(2):
                acc = mpmath.mpf(0)
                for ky in range(2):
                    for kx in range(3):
                        acc += xm2[(c * 4 + oy * 2 + ky) * 6 + ox * 3 + kx] ** 2
                refs2.append(mpmath.sqrt(acc))
    _assert_close(r2, refs2, 2.0**-88)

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

    # 境界値: odd LRN window (size=3) so each channel averages over a centered
    # neighborhood; edge channels see a truncated window.
    xl3 = _leaf((1, 5, 3, 2), 3310, device, 0.2, 2.0)
    r3 = F.local_response_norm(xl3, size=3, alpha=2e-4, beta=0.5, k=2.0)
    xm3 = _mp(xl3)
    refs3 = []
    C = 5
    for c in range(C):
        lo_c = max(0, c - 1)
        hi_c = min(C, c + 2)
        for pix in range(6):
            sq = sum(xm3[cc * 6 + pix] ** 2 for cc in range(lo_c, hi_c))
            div = (2.0 + mpmath.mpf(2e-4) / 3 * sq) ** mpmath.mpf(0.5)
            refs3.append(xm3[c * 6 + pix] / div)
    _assert_close(r3, refs3, 2.0**-88)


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
                            acc += (
                                xm[(src * 2 + n) * 3 + ci] * wm[(k * 3 + ci) * 4 + co]
                            )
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
    # "last window must start inside input+pad" reduction rule; 7/k3/s3/p1 is
    # an asymmetric-friendly extra check with a partial trailing window.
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


def test_avg_pool_ceil_asymmetric(device):
    # 境界値: ceil_mode with per-axis kernel/stride/padding, count_include_pad
    # both ways. One axis triggers the last-window reduction, the other keeps
    # its clipped trailing window; the divisor is derived per output cell.
    ih, iw = 7, 6
    kh, kw, sh, sw, ph, pw = 3, 2, 3, 2, 1, 0
    x = _leaf((1, 2, ih, iw), 3400, device)
    xm = _mp(x)
    oh = _pool_out(ih, kh, sh, ph, True)
    ow = _pool_out(iw, kw, sw, pw, True)
    for include in (True, False):
        r = F.avg_pool2d(
            x,
            (kh, kw),
            stride=(sh, sw),
            padding=(ph, pw),
            ceil_mode=True,
            count_include_pad=include,
        )
        ref_shape = F.avg_pool2d(
            x.hi,
            (kh, kw),
            stride=(sh, sw),
            padding=(ph, pw),
            ceil_mode=True,
            count_include_pad=include,
        ).shape
        assert tuple(r.shape) == tuple(ref_shape) == (1, 2, oh, ow)
        refs = []
        for c in range(2):
            for oy in range(oh):
                for ox in range(ow):
                    ys, xs = oy * sh - ph, ox * sw - pw
                    cnt = 0
                    acc = mpmath.mpf(0)
                    for ky in range(kh):
                        for kx in range(kw):
                            y, xx = ys + ky, xs + kx
                            if include:
                                if y < ih + ph and xx < iw + pw:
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
    assert tuple(r.shape) == tuple(
        F.avg_pool3d(x3.hi, 2, stride=2, ceil_mode=True).shape
    )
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
            refs.append(
                max(xm1[c * 7 + o * 2 + kk] for kk in range(3) if o * 2 + kk < 7)
            )
    _assert_close(r, refs)


def test_alpha_and_rounding_modes(device):
    x = _leaf((16,), 370, device)
    y = _leaf((16,), 371, device)
    xm, ym = _mp(x), _mp(y)
    r = torch.add(x, y, alpha=2.5)
    _assert_close(r, [a + mpmath.mpf(2.5) * b for a, b in zip(xm, ym)])
    r = torch.sub(x, y, alpha=0.5)
    _assert_close(r, [a - mpmath.mpf(0.5) * b for a, b in zip(xm, ym)])
    # alpha == 1 must be the plain add/sub (no spurious scaling).
    _assert_close(torch.add(x, y, alpha=1), [a + b for a, b in zip(xm, ym)])
    # rsub scales the first operand (the subtrahend): rsub(x, y, a) = y - a*x.
    r = torch.rsub(x, y, alpha=2.0)
    _assert_close(r, [b - mpmath.mpf(2.0) * a for a, b in zip(xm, ym)])

    a = _leaf((16,), 372, device, -20.0, 20.0)
    b = _leaf((16,), 373, device, 0.5, 3.0)
    am, bm = _mp(a), _mp(b)
    # rounding_mode=None is true division (full DD quotient, no rounding).
    r = torch.div(a, b)
    _assert_close(r, [u / v for u, v in zip(am, bm)], 2.0**-100)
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
    # floor_divide is div(rounding_mode="floor").
    r = torch.floor_divide(a, b)
    refs = [mpmath.floor(u / v) for u, v in zip(am, bm)]
    for got, ref in zip(_mp(r), refs):
        assert got == ref


def test_div_rounding_boundary(device):
    # 境界値: the true DD quotient is an exact integer whose lo tips it just
    # across the rounding boundary. a = n*b + tiny with tiny of either sign,
    # so floor/trunc must consult lo, not hi. Constructed so hi(a/b) rounds to
    # the integer while the DD value sits just above/below it.
    # Choose b = 4 (exact), and a values whose exact quotient is integer +- eps.
    # a = 12 + delta, b = 4 -> quotient 3 + delta/4.
    hi_a = torch.tensor(
        [12.0, 12.0, -12.0, -12.0, 20.0, 20.0], dtype=torch.float64, device=device
    )
    lo_a = torch.tensor(
        [1e-18, -1e-18, 1e-18, -1e-18, 3e-18, -3e-18],
        dtype=torch.float64,
        device=device,
    )
    a = DDTensor(hi_a, lo_a)
    b = DDTensor(
        torch.full((6,), 4.0, dtype=torch.float64, device=device),
        torch.zeros(6, dtype=torch.float64, device=device),
    )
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
    hi = torch.tensor(
        [2.0, 2.0, -3.0, 2.5, 3.5, -2.5, 1.3, -1.7], dtype=torch.float64, device=device
    )
    lo = torch.tensor(
        [2e-20, -2e-20, -1e-20, 1e-20, -1e-20, -1e-20, 0.0, 0.0],
        dtype=torch.float64,
        device=device,
    )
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


def test_floor_ceil_trunc_round_lo_boundaries(device):
    # 境界値: exhaustively probe the lo-decided boundaries.
    #  - hi an exact integer, lo of both signs and zero.
    #  - hi a half-integer at +-.5, lo tipping the half-even choice both ways.
    #  - zero with signed lo (trunc's sign rule keys off hi==0 & lo>=0).
    hi = torch.tensor(
        [
            5.0,
            5.0,
            5.0,  # integer hi with lo +, -, 0
            -5.0,
            -5.0,
            -5.0,  # negative integer hi with lo +, -, 0
            0.0,
            0.0,
            0.0,  # zero with lo +, -, 0
            4.5,
            4.5,
            4.5,  # even-side half: 4.5 -> half-even base 4
            5.5,
            5.5,
            5.5,  # odd-side half: 5.5 -> half-even base 6
            -4.5,
            -4.5,  # negative half both lo signs
        ],
        dtype=torch.float64,
        device=device,
    )
    lo = torch.tensor(
        [
            3e-19,
            -3e-19,
            0.0,
            3e-19,
            -3e-19,
            0.0,
            3e-19,
            -3e-19,
            0.0,
            2e-19,
            -2e-19,
            0.0,
            2e-19,
            -2e-19,
            0.0,
            2e-19,
            -2e-19,
        ],
        dtype=torch.float64,
        device=device,
    )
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

    # round half-to-even on the exact DD value. Ties (lo == 0) keep the even
    # neighbor; a nonzero lo breaks the tie strictly.
    r = torch.round(x)
    expected = [
        5,
        5,
        5,  # integer stays put regardless of lo
        -5,
        -5,
        -5,
        0,
        0,
        0,
        5,
        4,
        4,  # 4.5+eps -> 5 ; 4.5-eps -> 4 ; exact 4.5 -> even 4
        6,
        5,
        6,  # 5.5+eps -> 6 ; 5.5-eps -> 5 ; exact 5.5 -> even 6
        -4,
        -5,  # -4.5+eps -> -4 ; -4.5-eps -> -5
    ]
    for got, e, v in zip(_mp(r), expected, xm):
        assert got == e, (float(v), got, e)
