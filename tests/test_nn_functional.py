"""Forward accuracy tests for torch.nn.functional on DDTensor (phase 4b-1).

Each function is checked against an mpmath reference implementing the same
formula (including torch's own float64 formula constants where the op is
defined by them, e.g. gelu-tanh and selu). Forward only; autograd for
these ops is a later phase.
"""

import mpmath
import pytest
import torch
import torch.nn.functional as F

import torch_dd as dd
from torch_dd import DDTensor

from helpers import dd_to_mp

mpmath.mp.prec = 256

TOL = 2.0**-95


def _leaf(shape, seed, device, lo=-3.0, hi=3.0):
    gen = torch.Generator().manual_seed(seed)
    n = 1
    for s in shape:
        n *= s
    u = torch.rand(n, generator=gen, dtype=torch.float64) * (hi - lo) + lo
    tail = u * (torch.rand(n, generator=gen, dtype=torch.float64) - 0.5) * 2.0**-52
    pair = dd.from_hilo(u.to(device), tail.to(device))
    return DDTensor(pair.hi.reshape(shape), pair.lo.reshape(shape))


def _mp(t: DDTensor):
    return dd_to_mp(dd.DD(t.hi, t.lo))


def _assert_close(t: DDTensor, refs, tol=TOL):
    __tracebackhide__ = True
    assert isinstance(t, DDTensor)
    vals = _mp(t)
    assert len(vals) == len(refs)
    for v, r in zip(vals, refs):
        if r == 0:
            assert v == 0
        else:
            assert abs(float((v - r) / r)) <= tol


def _sigmoid(v):
    return 1 / (1 + mpmath.exp(-v))


def _softplus(v):
    return mpmath.log(1 + mpmath.exp(v))


_SQRT_2_OVER_PI = 0.7978845608028654  # torch's float64 gelu-tanh constant
_SELU_ALPHA = 1.6732632423543772848170429916717
_SELU_SCALE = 1.0507009873554804934193349852946


_ELEMENTWISE = {
    "relu": (lambda t: F.relu(t), lambda v: v if v > 0 else mpmath.mpf(0)),
    "relu6": (lambda t: F.relu6(t), lambda v: min(max(v, mpmath.mpf(0)), mpmath.mpf(6))),
    "leaky_relu": (
        lambda t: F.leaky_relu(t, 0.25),
        lambda v: v if v > 0 else mpmath.mpf(0.25) * v,
    ),
    "hardtanh": (
        lambda t: F.hardtanh(t, -1.5, 2.0),
        lambda v: min(max(v, mpmath.mpf(-1.5)), mpmath.mpf(2.0)),
    ),
    "threshold": (
        lambda t: F.threshold(t, 0.5, 7.0),
        lambda v: v if v > mpmath.mpf(0.5) else mpmath.mpf(7.0),
    ),
    "hardshrink": (
        lambda t: F.hardshrink(t, 0.5),
        lambda v: v if abs(v) > mpmath.mpf(0.5) else mpmath.mpf(0),
    ),
    "softshrink": (
        lambda t: F.softshrink(t, 0.5),
        lambda v: v - mpmath.mpf(0.5) if v > 0.5 else (v + mpmath.mpf(0.5) if v < -0.5 else mpmath.mpf(0)),
    ),
    "softsign": (lambda t: F.softsign(t), lambda v: v / (1 + abs(v))),
    "sigmoid": (lambda t: torch.sigmoid(t), _sigmoid),
    "logsigmoid": (lambda t: F.logsigmoid(t), lambda v: -_softplus(-v)),
    "silu": (lambda t: F.silu(t), lambda v: v * _sigmoid(v)),
    "softplus": (lambda t: F.softplus(t), _softplus),
    "elu": (
        lambda t: F.elu(t, alpha=1.5),
        lambda v: v if v > 0 else mpmath.mpf(1.5) * (mpmath.exp(v) - 1),
    ),
    "celu": (
        lambda t: F.celu(t, alpha=1.5),
        lambda v: v if v > 0 else mpmath.mpf(1.5) * (mpmath.exp(v / mpmath.mpf(1.5)) - 1),
    ),
    "selu": (
        lambda t: F.selu(t),
        lambda v: mpmath.mpf(_SELU_SCALE)
        * (v if v > 0 else mpmath.mpf(_SELU_ALPHA) * (mpmath.exp(v) - 1)),
    ),
    "mish": (lambda t: F.mish(t), lambda v: v * mpmath.tanh(_softplus(v))),
    "hardsigmoid": (
        lambda t: F.hardsigmoid(t),
        lambda v: min(max((v + 3) / 6, mpmath.mpf(0)), mpmath.mpf(1)),
    ),
    "hardswish": (
        lambda t: F.hardswish(t),
        lambda v: v * min(max((v + 3) / 6, mpmath.mpf(0)), mpmath.mpf(1)),
    ),
    "gelu_tanh": (
        lambda t: F.gelu(t, approximate="tanh"),
        lambda v: mpmath.mpf(0.5)
        * v
        * (1 + mpmath.tanh(mpmath.mpf(_SQRT_2_OVER_PI) * (v + mpmath.mpf(0.044715) * v**3))),
    ),
}


@pytest.mark.parametrize("name", sorted(_ELEMENTWISE))
def test_elementwise(device, name):
    fn, ref = _ELEMENTWISE[name]
    x = _leaf((32,), abs(hash(name)) % 1000, device)
    _assert_close(fn(x), [ref(v) for v in _mp(x)])


def test_tanhshrink(device):
    # x - tanh(x) ~ x**3/3 near zero: the subtraction amplifies tanh's
    # ~2**-103 absolute error by ~3/x**2, so tiny arguments cannot meet a
    # flat relative tolerance. Test away from zero and scale the bound.
    vals = [0.5, 1.2, -2.0, 3.0, -0.4]
    x = dd.from_tensor(torch.tensor(vals, dtype=torch.float64, device=device))
    xt = DDTensor(x.hi, x.lo)
    r = F.tanhshrink(xt)
    for v, got in zip(vals, _mp(r)):
        ref = mpmath.mpf(v) - mpmath.tanh(mpmath.mpf(v))
        amp = abs(v / ref)
        assert abs(float((got - ref) / ref)) <= 2.0**-98 * (1 + float(amp))


def test_softplus_threshold_passthrough(device):
    # Above beta*x > threshold torch returns x verbatim.
    x = _leaf((8,), 160, device, 21.0, 30.0)
    r = F.softplus(x)
    assert (r.hi == x.hi).all() and (r.lo == x.lo).all()


def test_prelu(device):
    x = _leaf((4, 6), 161, device)
    w = _leaf((1,), 162, device, 0.1, 0.9)
    r = F.prelu(x, w)
    wv = _mp(w)[0]
    refs = [v if v > 0 else wv * v for v in _mp(x)]
    _assert_close(r, refs)


def test_glu(device):
    x = _leaf((4, 8), 163, device)
    r = F.glu(x, dim=1)
    xm = _mp(x)
    refs = []
    for i in range(4):
        row = xm[i * 8 : (i + 1) * 8]
        for a, b in zip(row[:4], row[4:]):
            refs.append(a * _sigmoid(b))
    _assert_close(r, refs)


# ---------------------------------------------------------------- reductions


def test_amax_amin_mean(device):
    x = _leaf((4, 6), 164, device)
    xm = _mp(x)
    rows = [xm[i * 6 : (i + 1) * 6] for i in range(4)]
    _assert_close(torch.amax(x, dim=1), [max(r) for r in rows])
    _assert_close(torch.amin(x, dim=1), [min(r) for r in rows])
    _assert_close(x.mean(dim=1), [sum(r, mpmath.mpf(0)) / 6 for r in rows])
    _assert_close(x.mean(), [sum(xm, mpmath.mpf(0)) / 24])


def test_softmax_family(device):
    x = _leaf((4, 6), 165, device, -8.0, 8.0)
    xm = _mp(x)
    rows = [xm[i * 6 : (i + 1) * 6] for i in range(4)]

    def sm(row):
        m = max(row)
        es = [mpmath.exp(v - m) for v in row]
        s = sum(es, mpmath.mpf(0))
        return [e / s for e in es]

    _assert_close(F.softmax(x, dim=1), [v for r in rows for v in sm(r)])
    _assert_close(F.softmin(x, dim=1), [v for r in rows for v in sm([-v for v in r])])
    logs = [
        v - m - mpmath.log(sum(mpmath.exp(u - m) for u in r))
        for r in rows
        for m in [max(r)]
        for v in r
    ]
    _assert_close(F.log_softmax(x, dim=1), logs, 2.0**-92)


# ---------------------------------------------------------------- linear


def test_linear(device):
    x = _leaf((3, 5), 166, device)
    w = _leaf((2, 5), 167, device)
    b = _leaf((2,), 168, device)
    r = F.linear(x, w, b)
    assert r.shape == (3, 2)
    xm, wm, bm = _mp(x), _mp(w), _mp(b)
    refs = []
    for i in range(3):
        for j in range(2):
            acc = bm[j]
            for k in range(5):
                acc += xm[i * 5 + k] * wm[j * 5 + k]
            refs.append(acc)
    _assert_close(r, refs, 2.0**-92)


def test_bmm(device):
    a = _leaf((2, 3, 4), 169, device)
    b = _leaf((2, 4, 3), 170, device)
    r = torch.bmm(a, b)
    assert r.shape == (2, 3, 3)
    am, bm = _mp(a), _mp(b)
    refs = []
    for bi in range(2):
        for i in range(3):
            for j in range(3):
                acc = mpmath.mpf(0)
                for k in range(4):
                    acc += am[bi * 12 + i * 4 + k] * bm[bi * 12 + k * 3 + j]
                refs.append(acc)
    _assert_close(r, refs, 2.0**-92)


# ---------------------------------------------------------------- norms


def test_layer_norm(device):
    x = _leaf((4, 6), 171, device)
    w = _leaf((6,), 172, device, 0.5, 1.5)
    b = _leaf((6,), 173, device)
    r = F.layer_norm(x, (6,), w, b, eps=1e-5)
    xm, wm, bm = _mp(x), _mp(w), _mp(b)
    refs = []
    for i in range(4):
        row = xm[i * 6 : (i + 1) * 6]
        mu = sum(row, mpmath.mpf(0)) / 6
        var = sum((v - mu) ** 2 for v in row) / 6
        rstd = 1 / mpmath.sqrt(var + mpmath.mpf(1e-5))
        for k in range(6):
            refs.append((row[k] - mu) * rstd * wm[k] + bm[k])
    _assert_close(r, refs, 2.0**-90)


def test_rms_norm(device):
    x = _leaf((4, 6), 174, device)
    w = _leaf((6,), 175, device, 0.5, 1.5)
    r = F.rms_norm(x, (6,), w, eps=1e-6)
    xm, wm = _mp(x), _mp(w)
    refs = []
    for i in range(4):
        row = xm[i * 6 : (i + 1) * 6]
        ms = sum(v * v for v in row) / 6
        rrms = 1 / mpmath.sqrt(ms + mpmath.mpf(1e-6))
        for k in range(6):
            refs.append(row[k] * rrms * wm[k])
    _assert_close(r, refs, 2.0**-90)


# ---------------------------------------------------------------- losses


def test_mse_l1_losses(device):
    x = _leaf((24,), 176, device)
    y = _leaf((24,), 177, device)
    xm, ym = _mp(x), _mp(y)
    diffs = [a - b for a, b in zip(xm, ym)]
    _assert_close(F.mse_loss(x, y), [sum(d * d for d in diffs) / 24])
    _assert_close(F.mse_loss(x, y, reduction="sum"), [sum(d * d for d in diffs)])
    _assert_close(F.mse_loss(x, y, reduction="none"), [d * d for d in diffs])
    _assert_close(F.l1_loss(x, y), [sum(abs(d) for d in diffs) / 24])
    _assert_close(F.l1_loss(x, y, reduction="none"), [abs(d) for d in diffs])


# ---------------------------------------------------------------- dropout


def test_dropout(device):
    x = _leaf((256,), 178, device, 1.0, 2.0)
    # Eval mode is the identity, bit for bit.
    r = F.dropout(x, p=0.5, training=False)
    assert (r.hi == x.hi).all() and (r.lo == x.lo).all()
    # Training mode: each element is either exactly 0 or exactly x/(1-p),
    # with the same mask applied to hi and lo.
    r = F.dropout(x, p=0.5, training=True)
    scaled = dd.mul_d(dd.DD(x.hi, x.lo), torch.full_like(x.hi, 2.0))
    zero = r.hi == 0
    assert (zero | (r.hi == scaled.hi)).all()
    assert ((r.lo == 0) == zero).all() | (r.lo == scaled.lo).all()
    frac = zero.double().mean().item()
    assert 0.3 < frac < 0.7


# ------------------------------------------------------- tranche 2: erf/gelu


def test_erf_erfc(device):
    x = _leaf((48,), 180, device, -12.0, 12.0)
    _assert_close(torch.erf(x), [mpmath.erf(v) for v in _mp(x)], 2.0**-99)
    _assert_close(torch.erfc(x), [mpmath.erfc(v) for v in _mp(x)], 2.0**-96)


def test_gelu_exact(device):
    x = _leaf((32,), 181, device)
    r = F.gelu(x)
    refs = [
        mpmath.mpf(0.5) * v * (1 + mpmath.erf(v / mpmath.sqrt(2))) for v in _mp(x)
    ]
    _assert_close(r, refs, 2.0**-97)


def test_clamp(device):
    x = _leaf((32,), 182, device)
    r = torch.clamp(x, -1.0, 1.5)
    refs = [min(max(v, mpmath.mpf(-1.0)), mpmath.mpf(1.5)) for v in _mp(x)]
    _assert_close(r, refs)


# ------------------------------------------------------- tranche 2: norms


def test_vector_norm_and_normalize(device):
    x = _leaf((4, 6), 183, device)
    xm = _mp(x)
    rows = [xm[i * 6 : (i + 1) * 6] for i in range(4)]
    norms = [mpmath.sqrt(sum(v * v for v in r)) for r in rows]
    _assert_close(torch.linalg.vector_norm(x, 2, dim=1), norms, 2.0**-92)
    _assert_close(
        torch.linalg.vector_norm(x, 1, dim=1),
        [sum(abs(v) for v in r) for r in rows],
        2.0**-92,
    )
    r = F.normalize(x, p=2.0, dim=1)
    refs = [v / n for row, n in zip(rows, norms) for v in row]
    _assert_close(r, refs, 2.0**-90)


def test_batch_norm_eval(device):
    x = _leaf((3, 4, 5), 184, device)
    rm = _leaf((4,), 185, device, -0.5, 0.5)
    rv = _leaf((4,), 186, device, 0.5, 1.5)
    w = _leaf((4,), 187, device, 0.5, 1.5)
    b = _leaf((4,), 188, device)
    r = F.batch_norm(x, rm, rv, w, b, training=False, eps=1e-5)
    xm, rmm, rvm, wm, bm = _mp(x), _mp(rm), _mp(rv), _mp(w), _mp(b)
    refs = []
    for i in range(3):
        for c in range(4):
            for k in range(5):
                v = xm[i * 20 + c * 5 + k]
                refs.append(
                    (v - rmm[c]) / mpmath.sqrt(rvm[c] + mpmath.mpf(1e-5)) * wm[c] + bm[c]
                )
    _assert_close(r, refs, 2.0**-90)


def test_batch_norm_training(device):
    x = _leaf((3, 4, 5), 189, device)
    w = _leaf((4,), 190, device, 0.5, 1.5)
    b = _leaf((4,), 191, device)
    r = F.batch_norm(x, None, None, w, b, training=True, eps=1e-5)
    xm, wm, bm = _mp(x), _mp(w), _mp(b)
    refs = []
    for c in range(4):
        vals = [xm[i * 20 + c * 5 + k] for i in range(3) for k in range(5)]
        mu = sum(vals, mpmath.mpf(0)) / 15
        var = sum((v - mu) ** 2 for v in vals) / 15
        rstd = 1 / mpmath.sqrt(var + mpmath.mpf(1e-5))
        for i in range(3):
            for k in range(5):
                v = xm[i * 20 + c * 5 + k]
                # store row-major position later
        refs.append((mu, rstd))
    out_refs = []
    for i in range(3):
        for c in range(4):
            mu, rstd = refs[c]
            for k in range(5):
                v = xm[i * 20 + c * 5 + k]
                out_refs.append((v - mu) * rstd * wm[c] + bm[c])
    _assert_close(r, out_refs, 2.0**-88)


def test_group_norm(device):
    x = _leaf((2, 4, 3), 192, device)
    w = _leaf((4,), 193, device, 0.5, 1.5)
    b = _leaf((4,), 194, device)
    r = F.group_norm(x, 2, w, b, eps=1e-5)
    xm, wm, bm = _mp(x), _mp(w), _mp(b)
    out_refs = [None] * 24
    for n in range(2):
        for g in range(2):
            vals = [xm[n * 12 + (g * 2 + cc) * 3 + k] for cc in range(2) for k in range(3)]
            mu = sum(vals, mpmath.mpf(0)) / 6
            var = sum((v - mu) ** 2 for v in vals) / 6
            rstd = 1 / mpmath.sqrt(var + mpmath.mpf(1e-5))
            for cc in range(2):
                c = g * 2 + cc
                for k in range(3):
                    idx = n * 12 + c * 3 + k
                    out_refs[idx] = (xm[idx] - mu) * rstd * wm[c] + bm[c]
    _assert_close(r, out_refs, 2.0**-88)


def test_instance_norm(device):
    x = _leaf((2, 3, 4), 195, device)
    r = F.instance_norm(x, None, None, None, None, True, 0.1, 1e-5)
    xm = _mp(x)
    out_refs = []
    for n in range(2):
        for c in range(3):
            vals = [xm[n * 12 + c * 4 + k] for k in range(4)]
            mu = sum(vals, mpmath.mpf(0)) / 4
            var = sum((v - mu) ** 2 for v in vals) / 4
            rstd = 1 / mpmath.sqrt(var + mpmath.mpf(1e-5))
            out_refs.extend((v - mu) * rstd for v in vals)
    _assert_close(r, out_refs, 2.0**-88)


# ------------------------------------------------------- tranche 2: losses


def test_smooth_l1_and_huber(device):
    x = _leaf((24,), 196, device)
    y = _leaf((24,), 197, device)
    xm, ym = _mp(x), _mp(y)
    beta = mpmath.mpf(1.0)
    sl1 = [
        (d * d) / (2 * beta) if abs(d) < beta else abs(d) - beta / 2
        for d in (a - b for a, b in zip(xm, ym))
    ]
    _assert_close(F.smooth_l1_loss(x, y, reduction="none"), sl1)
    _assert_close(F.smooth_l1_loss(x, y), [sum(sl1, mpmath.mpf(0)) / 24])
    delta = mpmath.mpf(1.0)
    hub = [
        (d * d) / 2 if abs(d) <= delta else delta * (abs(d) - delta / 2)
        for d in (a - b for a, b in zip(xm, ym))
    ]
    _assert_close(F.huber_loss(x, y, reduction="none"), hub)


def test_kl_div(device):
    x = _leaf((24,), 198, device, -3.0, -0.1)  # log-space input
    t = _leaf((24,), 199, device, 0.05, 1.0)
    xm, tm = _mp(x), _mp(t)
    refs = [tv * (mpmath.log(tv) - v) for v, tv in zip(xm, tm)]
    _assert_close(F.kl_div(x, t, reduction="none"), refs, 2.0**-92)
    lt = _leaf((24,), 200, device, -3.0, -0.1)
    ltm = _mp(lt)
    refs = [mpmath.exp(tv) * (tv - v) for v, tv in zip(xm, ltm)]
    _assert_close(F.kl_div(x, lt, reduction="none", log_target=True), refs, 2.0**-92)


def test_poisson_nll(device):
    x = _leaf((24,), 201, device)
    t = _leaf((24,), 202, device, 0.0, 5.0)
    xm, tm = _mp(x), _mp(t)
    refs = [mpmath.exp(v) - tv * v for v, tv in zip(xm, tm)]
    _assert_close(
        F.poisson_nll_loss(x, t, log_input=True, full=False, reduction="none"),
        refs,
        2.0**-92,
    )


def test_gaussian_nll(device):
    x = _leaf((24,), 203, device)
    t = _leaf((24,), 204, device)
    var = _leaf((24,), 205, device, 0.5, 2.0)
    xm, tm, vm = _mp(x), _mp(t), _mp(var)
    refs = [
        mpmath.mpf(0.5) * (mpmath.log(vv) + (a - b) ** 2 / vv)
        for a, b, vv in zip(xm, tm, vm)
    ]
    _assert_close(F.gaussian_nll_loss(x, t, var, full=False, reduction="none"), refs, 2.0**-90)


def test_bce(device):
    x = _leaf((24,), 206, device, 0.05, 0.95)
    t = _leaf((24,), 207, device, 0.0, 1.0)
    w = _leaf((24,), 208, device, 0.5, 1.5)
    xm, tm, wm = _mp(x), _mp(t), _mp(w)
    refs = [
        -ww * (tv * mpmath.log(v) + (1 - tv) * mpmath.log(1 - v))
        for v, tv, ww in zip(xm, tm, wm)
    ]
    _assert_close(F.binary_cross_entropy(x, t, w, reduction="none"), refs, 2.0**-90)


def test_bce_with_logits(device):
    x = _leaf((24,), 209, device, -30.0, 30.0)
    t = _leaf((24,), 210, device, 0.0, 1.0)
    xm, tm = _mp(x), _mp(t)
    refs = [
        (1 - tv) * v + mpmath.log(1 + mpmath.exp(-v)) for v, tv in zip(xm, tm)
    ]
    _assert_close(F.binary_cross_entropy_with_logits(x, t, reduction="none"), refs, 2.0**-90)


def test_nll_and_cross_entropy(device):
    x = _leaf((5, 4), 211, device)
    logp = F.log_softmax(x, dim=1)
    target = torch.tensor([0, 3, 1, 1, 2], device=device)
    w = _leaf((4,), 212, device, 0.5, 1.5)
    r = F.nll_loss(logp, target, w, reduction="none")
    lm, wm = _mp(logp), _mp(w)
    refs = [-wm[t] * lm[i * 4 + t] for i, t in enumerate(target.cpu().tolist())]
    _assert_close(r, refs, 2.0**-90)
    ce = F.cross_entropy(x, target, reduction="none")
    refs_ce = [-lm[i * 4 + t] for i, t in enumerate(target.cpu().tolist())]
    _assert_close(ce, refs_ce, 2.0**-90)


# ------------------------------------------------------- tranche 2: distances


def test_cosine_similarity(device):
    a = _leaf((4, 6), 213, device)
    b = _leaf((4, 6), 214, device)
    am, bm = _mp(a), _mp(b)
    refs = []
    for i in range(4):
        ra = am[i * 6 : (i + 1) * 6]
        rb = bm[i * 6 : (i + 1) * 6]
        dot = sum(x * y for x, y in zip(ra, rb))
        na = mpmath.sqrt(sum(v * v for v in ra))
        nb = mpmath.sqrt(sum(v * v for v in rb))
        refs.append(dot / (na * nb))
    _assert_close(F.cosine_similarity(a, b, dim=1), refs, 2.0**-88)


def test_pairwise_distance(device):
    a = _leaf((4, 6), 215, device)
    b = _leaf((4, 6), 216, device)
    am, bm = _mp(a), _mp(b)
    refs = []
    for i in range(4):
        # torch adds eps to the signed difference before the norm.
        d = [x - y for x, y in zip(am[i * 6 : (i + 1) * 6], bm[i * 6 : (i + 1) * 6])]
        refs.append(mpmath.sqrt(sum((v + mpmath.mpf(1e-6)) ** 2 for v in d)))
    _assert_close(F.pairwise_distance(a, b), refs, 2.0**-88)
