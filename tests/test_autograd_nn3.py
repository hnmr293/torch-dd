"""Gradient tests for the structural nn.functional ops on DDTensor
(autograd tranche 3): pooling, convolution, embedding(_bag), interpolation,
grid_sample, attention and ctc_loss.

These backward passes are structural (scatter / distribute / adjoint of a
linear map), so the primary check is fidelity: the DD gradient's hi word
matches torch's own float64 gradient. Where the value flow is a pure gather
or exact average, the full DD gradient is additionally exact.
"""

import mpmath
import pytest
import torch
import torch.nn.functional as F

import torch_dd as dd
from torch_dd import DDTensor

from helpers import dd_to_mp

mpmath.mp.prec = 256


def _leaf(shape, seed, device, lo=-1.5, hi=1.5):
    gen = torch.Generator().manual_seed(seed)
    n = 1
    for s in shape:
        n *= s
    u = torch.rand(n, generator=gen, dtype=torch.float64) * (hi - lo) + lo
    hi_t = u.reshape(shape).to(device)
    return DDTensor(hi_t, torch.zeros_like(hi_t), requires_grad=True)


def _plain(t: DDTensor):
    return t.hi.detach().clone().requires_grad_(True)


def _fidelity(dd_grad, plain_grad, tol=1e-11):
    __tracebackhide__ = True
    assert isinstance(dd_grad, DDTensor)
    denom = plain_grad.abs().clamp(min=1.0)
    assert ((dd_grad.hi - plain_grad).abs() / denom <= tol).all()


def _run(fn, leaves, plains):
    out = fn(*leaves)
    (out if not isinstance(out, tuple) else out[0]).sum().backward()
    pout = fn(*plains)
    (pout if not isinstance(pout, tuple) else pout[0]).sum().backward()


# ---------------------------------------------------------------- max pooling


@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_max_pool_gradient(device, ndim):
    shape = {1: (1, 2, 8), 2: (1, 2, 6, 6), 3: (1, 1, 4, 4, 4)}[ndim]
    fn = {1: F.max_pool1d, 2: F.max_pool2d, 3: F.max_pool3d}[ndim]
    x = _leaf(shape, 700 + ndim, device)
    px = _plain(x)
    _run(lambda a: fn(a, 2), [x], [px])
    _fidelity(x.grad, px.grad)
    # the gradient is a pure gather of 1s to argmax cells: exact in DD.
    assert (x.grad.lo == 0).all()


def test_adaptive_max_pool_gradient(device):
    x = _leaf((1, 2, 6, 6), 704, device)
    px = _plain(x)
    _run(lambda a: F.adaptive_max_pool2d(a, (3, 3)), [x], [px])
    _fidelity(x.grad, px.grad)
    assert (x.grad.lo == 0).all()


def test_max_unpool_uses_gather(device):
    # max_unpool backward routes through aten.gather.
    x = _leaf((1, 1, 4, 4), 705, device)
    pooled_hi, idx = F.max_pool2d(x.hi, 2, return_indices=True)
    xin = _leaf((1, 1, 2, 2), 706, device)
    pin = _plain(xin)
    _run(lambda a: F.max_unpool2d(a, idx, 2), [xin], [pin])
    _fidelity(xin.grad, pin.grad)


# ---------------------------------------------------------------- embedding


def test_embedding_gradient(device):
    w = _leaf((6, 4), 707, device)
    idx = torch.tensor([1, 3, 0, 3, 1], device=device)  # repeats -> accumulation
    pw = _plain(w)
    _run(lambda a: F.embedding(idx, a), [w], [pw])
    _fidelity(w.grad, pw.grad)
    # precision: grad_weight[k] is the exact sum of upstream 1s over rows using
    # k; with a ones upstream every used row's grad is an integer count.
    counts = torch.bincount(idx, minlength=6).to(torch.float64)
    expected = counts.reshape(6, 1).expand(6, 4)
    assert (w.grad.hi == expected).all() and (w.grad.lo == 0).all()


def test_embedding_padding_idx_gradient(device):
    w = _leaf((6, 4), 708, device)
    idx = torch.tensor([1, 2, 2, 0], device=device)
    pw = _plain(w)
    _run(lambda a: F.embedding(idx, a, padding_idx=2), [w], [pw])
    _fidelity(w.grad, pw.grad)
    assert (w.grad.hi[2] == 0).all()  # padding row gets no gradient


# ---------------------------------------------------------------- avg pooling


@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_avg_pool_gradient(device, ndim):
    shape = {1: (1, 2, 8), 2: (1, 2, 6, 6), 3: (1, 1, 4, 4, 4)}[ndim]
    fn = {1: F.avg_pool1d, 2: F.avg_pool2d, 3: F.avg_pool3d}[ndim]
    x = _leaf(shape, 710 + ndim, device)
    px = _plain(x)
    _run(lambda a: fn(a, 2), [x], [px])
    _fidelity(x.grad, px.grad)


def test_avg_pool_padded_gradient(device):
    for include in (True, False):
        x = _leaf((1, 2, 7, 7), 713, device)
        px = _plain(x)
        _run(
            lambda a: F.avg_pool2d(
                a, 3, stride=2, padding=1, count_include_pad=include
            ),
            [x],
            [px],
        )
        _fidelity(x.grad, px.grad)


def test_adaptive_avg_pool_gradient(device):
    # includes an overlapping-window configuration (6 -> 4).
    for out in ((3, 3), (4, 4)):
        x = _leaf((1, 2, 6, 6), 714, device)
        px = _plain(x)
        _run(lambda a: F.adaptive_avg_pool2d(a, out), [x], [px])
        _fidelity(x.grad, px.grad)


def test_lp_pool_gradient(device):
    x = _leaf((1, 2, 6, 6), 715, device, 0.3, 2.0)
    px = _plain(x)
    _run(lambda a: F.lp_pool2d(a, 2, 2), [x], [px])
    _fidelity(x.grad, px.grad)


# ---------------------------------------------------------------- convolution


def test_conv_gradients(device):
    cases = [
        (F.conv1d, (1, 2, 8), (3, 2, 3), (3,), dict(stride=2, padding=1)),
        (F.conv2d, (2, 4, 5, 6), (6, 4, 3, 3), (6,), dict(stride=2, padding=1)),
        (F.conv3d, (1, 1, 4, 4, 4), (2, 1, 2, 2, 2), (2,), {}),
    ]
    for fn, xs, ws, bs, kw in cases:
        x, w, b = _leaf(xs, 720, device), _leaf(ws, 721, device), _leaf(bs, 722, device)
        px, pw, pb = _plain(x), _plain(w), _plain(b)
        _run(lambda a, c, d: fn(a, c, d, **kw), [x, w, b], [px, pw, pb])
        _fidelity(x.grad, px.grad)
        _fidelity(w.grad, pw.grad)
        _fidelity(b.grad, pb.grad)


def test_conv_grouped_dilated_gradient(device):
    x, w = _leaf((1, 4, 7, 7), 723, device), _leaf((4, 2, 2, 2), 724, device)
    px, pw = _plain(x), _plain(w)
    _run(lambda a, c: F.conv2d(a, c, None, groups=2, dilation=2), [x, w], [px, pw])
    _fidelity(x.grad, px.grad)
    _fidelity(w.grad, pw.grad)


def test_conv_transpose_gradient(device):
    x, w, b = (
        _leaf((1, 3, 4, 4), 725, device),
        _leaf((3, 2, 3, 3), 726, device),
        _leaf((2,), 727, device),
    )
    px, pw, pb = _plain(x), _plain(w), _plain(b)
    _run(
        lambda a, c, d: F.conv_transpose2d(
            a, c, d, stride=2, padding=1, output_padding=1
        ),
        [x, w, b],
        [px, pw, pb],
    )
    _fidelity(x.grad, px.grad)
    _fidelity(w.grad, pw.grad)
    _fidelity(b.grad, pb.grad)


# ---------------------------------------------------------------- interpolate


@pytest.mark.parametrize(
    "kw",
    [
        dict(size=8, mode="nearest"),
        dict(size=9, mode="linear", align_corners=False),
        dict(size=9, mode="linear", align_corners=True),
    ],
)
def test_interpolate_1d_gradient(device, kw):
    x = _leaf((1, 2, 5), 730, device)
    px = _plain(x)
    _run(lambda a: F.interpolate(a, **kw), [x], [px])
    _fidelity(x.grad, px.grad)


@pytest.mark.parametrize(
    "kw",
    [
        dict(size=(8, 9), mode="nearest"),
        dict(size=(8, 9), mode="bilinear", align_corners=False),
        dict(size=(8, 9), mode="bilinear", align_corners=True),
        dict(size=(8, 9), mode="bicubic", align_corners=False),
        dict(size=(3, 4), mode="bilinear", antialias=True),
    ],
)
def test_interpolate_2d_gradient(device, kw):
    x = _leaf((1, 2, 5, 6), 731, device)
    px = _plain(x)
    _run(lambda a: F.interpolate(a, **kw), [x], [px])
    _fidelity(x.grad, px.grad)


def test_interpolate_3d_gradient(device):
    x = _leaf((1, 1, 3, 4, 4), 732, device)
    px = _plain(x)
    _run(
        lambda a: F.interpolate(
            a, size=(5, 6, 6), mode="trilinear", align_corners=False
        ),
        [x],
        [px],
    )
    _fidelity(x.grad, px.grad)


@pytest.mark.parametrize("mode", ["reflect", "replicate"])
def test_pad_gradient(device, mode):
    x = _leaf((1, 2, 5, 5), 733, device)
    px = _plain(x)
    _run(lambda a: F.pad(a, (1, 2, 2, 1), mode=mode), [x], [px])
    _fidelity(x.grad, px.grad)


# ---------------------------------------------------------------- embedding_bag


@pytest.mark.parametrize("mode", ["sum", "mean", "max"])
def test_embedding_bag_gradient(device, mode):
    w = _leaf((8, 4), 734, device)
    idx = torch.tensor([1, 3, 0, 2, 2, 4, 1], device=device)
    off = torch.tensor([0, 3, 3, 5], device=device)
    pw = _plain(w)
    _run(lambda a: F.embedding_bag(idx, a, off, mode=mode), [w], [pw])
    _fidelity(w.grad, pw.grad)


def test_embedding_bag_per_sample_weights_gradient(device):
    w = _leaf((8, 4), 735, device)
    idx = torch.tensor([1, 3, 0, 2, 2, 4, 1], device=device)
    off = torch.tensor([0, 3, 3, 5], device=device)
    psw = (
        torch.rand(7, generator=torch.Generator().manual_seed(736), dtype=torch.float64)
        + 0.5
    ).to(device)
    pw = _plain(w)
    _run(
        lambda a: F.embedding_bag(idx, a, off, mode="sum", per_sample_weights=psw),
        [w],
        [pw],
    )
    _fidelity(w.grad, pw.grad)


# ---------------------------------------------------------------- attention


@pytest.mark.parametrize("kw", [{}, dict(is_causal=True)])
def test_sdpa_gradient(device, kw):
    q, k, v = (
        _leaf((2, 3, 4, 5), 737, device),
        _leaf((2, 3, 6, 5), 738, device),
        _leaf((2, 3, 6, 5), 739, device),
    )
    pq, pk, pv = _plain(q), _plain(k), _plain(v)
    _run(
        lambda a, b, c: F.scaled_dot_product_attention(a, b, c, **kw),
        [q, k, v],
        [pq, pk, pv],
    )
    _fidelity(q.grad, pq.grad)
    _fidelity(k.grad, pk.grad)
    _fidelity(v.grad, pv.grad)


def test_sdpa_masked_gradient(device):
    q, k, v = (
        _leaf((2, 3, 4, 5), 740, device),
        _leaf((2, 3, 6, 5), 741, device),
        _leaf((2, 3, 6, 5), 742, device),
    )
    mask = (torch.rand(4, 6, generator=torch.Generator().manual_seed(743)) > 0.3).to(
        device
    )
    pq, pk, pv = _plain(q), _plain(k), _plain(v)
    _run(
        lambda a, b, c: F.scaled_dot_product_attention(a, b, c, attn_mask=mask),
        [q, k, v],
        [pq, pk, pv],
    )
    _fidelity(q.grad, pq.grad)
    _fidelity(k.grad, pk.grad)
    _fidelity(v.grad, pv.grad)


# ---------------------------------------------------------------- grid_sample


@pytest.mark.parametrize("mode", ["bilinear", "nearest", "bicubic"])
@pytest.mark.parametrize("pad", ["zeros", "border", "reflection"])
def test_grid_sample_input_gradient(device, mode, pad):
    x = _leaf((1, 2, 5, 5), 750, device)
    gen = torch.Generator().manual_seed(751)
    grid = (torch.rand(1, 3, 4, 2, generator=gen, dtype=torch.float64) * 2.4 - 1.2).to(
        device
    )
    px = _plain(x)
    _run(
        lambda a: F.grid_sample(
            a, grid, mode=mode, padding_mode=pad, align_corners=False
        ),
        [x],
        [px],
    )
    _fidelity(x.grad, px.grad, tol=1e-10)


@pytest.mark.parametrize("pad", ["zeros", "border", "reflection"])
@pytest.mark.parametrize("ac", [False, True])
def test_grid_sample_grid_gradient(device, pad, ac):
    # gradient w.r.t. the sampling grid (bilinear), all padding transforms.
    x = _leaf((1, 2, 5, 5), 752, device)
    gen = torch.Generator().manual_seed(753)
    grid_hi = (
        torch.rand(1, 3, 4, 2, generator=gen, dtype=torch.float64) * 2.4 - 1.2
    ).to(device)
    gd = grid_hi.clone().requires_grad_(True)
    gp = grid_hi.clone().requires_grad_(True)
    px = _plain(x)
    F.grid_sample(
        x, gd, mode="bilinear", padding_mode=pad, align_corners=ac
    ).sum().backward()
    F.grid_sample(
        px, gp, mode="bilinear", padding_mode=pad, align_corners=ac
    ).sum().backward()
    denom = gp.grad.abs().clamp(min=1.0)
    assert ((gd.grad - gp.grad).abs() / denom <= 1e-10).all()


# ---------------------------------------------------------------- ctc_loss


@pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
def test_ctc_loss_gradient(device, reduction):
    gen = torch.Generator().manual_seed(760)
    lp = F.log_softmax(torch.randn(6, 2, 5, generator=gen, dtype=torch.float64), 2).to(
        device
    )
    d = DDTensor(lp.clone(), torch.zeros_like(lp), requires_grad=True)
    p = lp.clone().requires_grad_(True)
    targets = torch.tensor([[1, 2, 3], [3, 1, 0]], device=device)
    il = torch.tensor([6, 6], device=device)
    tl = torch.tensor([3, 2], device=device)
    r1 = F.ctc_loss(d, targets, il, tl, blank=0, reduction=reduction)
    r2 = F.ctc_loss(p, targets, il, tl, blank=0, reduction=reduction)
    (r1.sum() if reduction == "none" else r1).backward()
    (r2.sum() if reduction == "none" else r2).backward()
    _fidelity(d.grad, p.grad, tol=1e-10)
    # the gradient columns sum to ~0 per time step (softmax - posterior).
    assert d.grad.hi.sum(2).abs().max().item() < 1e-9


def test_ctc_loss_variable_length_gradient(device):
    gen = torch.Generator().manual_seed(761)
    lp = F.log_softmax(torch.randn(8, 2, 5, generator=gen, dtype=torch.float64), 2).to(
        device
    )
    d = DDTensor(lp.clone(), torch.zeros_like(lp), requires_grad=True)
    p = lp.clone().requires_grad_(True)
    targets = torch.tensor([[1, 2, 3, 4], [2, 3, 0, 0]], device=device)
    il = torch.tensor([8, 6], device=device)
    tl = torch.tensor([4, 2], device=device)
    F.ctc_loss(d, targets, il, tl, blank=0, reduction="sum").backward()
    F.ctc_loss(p, targets, il, tl, blank=0, reduction="sum").backward()
    _fidelity(d.grad, p.grad, tol=1e-10)
    # sample 1 ends at t=6: the last two time steps get no gradient.
    assert (d.grad.hi[6:, 1] == 0).all()
