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


def _dd_from(his, los=None, device="cpu"):
    """Build a DDTensor from explicit hi (and optional lo) float lists.

    Used for boundary tests that must land exactly on activation kink
    points and that need a nonzero lo part to verify the DD (lo) word,
    which random leaves never place at an exact kink.
    """
    hi = torch.tensor([float(h) for h in his], dtype=torch.float64)
    if los is None:
        lo = torch.zeros_like(hi)
    else:
        lo = torch.tensor([float(x) for x in los], dtype=torch.float64)
    pair = dd.from_hilo(hi.to(device), lo.to(device))
    return DDTensor(pair.hi, pair.lo)


def _bracket(pivot, lo_word=None):
    """Three test points straddling a piecewise pivot, as (hi, lo) pairs.

    - the exact pivot with lo == 0 (tests the tie exactly at the kink),
    - the pivot with a small negative lo (DD value just below the pivot),
    - the pivot with a small positive lo (DD value just above the pivot).

    Perturbing only lo keeps hi == pivot, so from_hilo normalization does
    not move the point off the pivot's hi word, yet the sub-ulp lo decides
    the branch. Both the impl (lexicographic DD compare) and the mpmath
    reference (exact hi+lo) resolve the tie identically, so no reference
    mismatch is possible; the point is to verify the lo word propagates.
    """
    if lo_word is None:
        # ulp(pivot)/4, or a tiny absolute step when pivot == 0.
        lo_word = abs(pivot) * 2.0**-54 if pivot != 0.0 else 2.0**-60
    return [
        (pivot, 0.0),
        (pivot, -lo_word),
        (pivot, lo_word),
    ]


def _sigmoid(v):
    return 1 / (1 + mpmath.exp(-v))


def _softplus(v):
    return mpmath.log(1 + mpmath.exp(v))


_SQRT_2_OVER_PI = 0.7978845608028654  # torch's float64 gelu-tanh constant
_SELU_ALPHA = 1.6732632423543772848170429916717
_SELU_SCALE = 1.0507009873554804934193349852946


_ELEMENTWISE = {
    "relu": (lambda t: F.relu(t), lambda v: v if v > 0 else mpmath.mpf(0)),
    "relu6": (
        lambda t: F.relu6(t),
        lambda v: min(max(v, mpmath.mpf(0)), mpmath.mpf(6)),
    ),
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
        lambda v: (
            v - mpmath.mpf(0.5)
            if v > 0.5
            else (v + mpmath.mpf(0.5) if v < -0.5 else mpmath.mpf(0))
        ),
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
        lambda v: (
            v if v > 0 else mpmath.mpf(1.5) * (mpmath.exp(v / mpmath.mpf(1.5)) - 1)
        ),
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
        * (
            1
            + mpmath.tanh(
                mpmath.mpf(_SQRT_2_OVER_PI) * (v + mpmath.mpf(0.044715) * v**3)
            )
        ),
    ),
}


@pytest.mark.parametrize("name", sorted(_ELEMENTWISE))
def test_elementwise(device, name):
    fn, ref = _ELEMENTWISE[name]
    x = _leaf((32,), abs(hash(name)) % 1000, device)
    _assert_close(fn(x), [ref(v) for v in _mp(x)])


# Kink points for each piecewise activation. Random leaves in [-3, 3] never
# land exactly on these, so the parametrized test above leaves the branch
# boundaries unverified. Each case drives the exact pivot (lo == 0) and the
# DD values immediately either side of it (nonzero lo), then compares against
# the same mpmath formula. The impl decides the tie with a strict/lexicographic
# DD comparison and the mpmath reference uses the exact hi+lo, so they resolve
# every tie identically (e.g. relu(0)=0, threshold uses > not >=).
def _pts(*pivots):
    out = []
    for p in pivots:
        out.extend(_bracket(p))
    return out


_KINK_CASES = {
    # name: (fn, mpmath ref, list of (hi, lo) points bracketing the kink(s))
    "relu": (
        lambda t: F.relu(t),
        lambda v: v if v > 0 else mpmath.mpf(0),
        _pts(0.0),
    ),
    "relu6": (
        lambda t: F.relu6(t),
        lambda v: min(max(v, mpmath.mpf(0)), mpmath.mpf(6)),
        _pts(0.0, 6.0),
    ),
    "leaky_relu": (
        lambda t: F.leaky_relu(t, 0.25),
        lambda v: v if v > 0 else mpmath.mpf(0.25) * v,
        _pts(0.0),
    ),
    "hardtanh": (
        lambda t: F.hardtanh(t, -1.5, 2.0),
        lambda v: min(max(v, mpmath.mpf(-1.5)), mpmath.mpf(2.0)),
        _pts(-1.5, 2.0),
    ),
    "threshold": (
        lambda t: F.threshold(t, 0.5, 7.0),
        lambda v: v if v > mpmath.mpf(0.5) else mpmath.mpf(7.0),
        _pts(0.5),
    ),
    "hardshrink": (
        lambda t: F.hardshrink(t, 0.5),
        lambda v: v if abs(v) > mpmath.mpf(0.5) else mpmath.mpf(0),
        _pts(-0.5, 0.5),
    ),
    "softshrink": (
        lambda t: F.softshrink(t, 0.5),
        lambda v: (
            v - mpmath.mpf(0.5)
            if v > 0.5
            else (v + mpmath.mpf(0.5) if v < -0.5 else mpmath.mpf(0))
        ),
        _pts(-0.5, 0.5),
    ),
    "hardsigmoid": (
        lambda t: F.hardsigmoid(t),
        lambda v: min(max((v + 3) / 6, mpmath.mpf(0)), mpmath.mpf(1)),
        _pts(-3.0, 3.0),
    ),
    "hardswish": (
        lambda t: F.hardswish(t),
        lambda v: v * min(max((v + 3) / 6, mpmath.mpf(0)), mpmath.mpf(1)),
        _pts(-3.0, 3.0),
    ),
    # elu/celu/selu are smooth (C1) at 0 -- there is no kink, and their
    # negative branch alpha*(exp(x)-1) loses relative precision to
    # cancellation as x->0 (no expm1 primitive). The boundary of interest is
    # the internal where(x>0) branch switch: drive the exact pivot (selected
    # into the negative branch, result exactly 0) and a well-conditioned
    # point in each branch, not a sub-ulp straddle of the cancellation zone.
    "elu": (
        lambda t: F.elu(t, alpha=1.5),
        lambda v: v if v > 0 else mpmath.mpf(1.5) * (mpmath.exp(v) - 1),
        [(0.0, 0.0), (-0.5, -0.5 * 2.0**-54), (0.5, 0.5 * 2.0**-54)],
    ),
    "celu": (
        lambda t: F.celu(t, alpha=1.5),
        lambda v: (
            v if v > 0 else mpmath.mpf(1.5) * (mpmath.exp(v / mpmath.mpf(1.5)) - 1)
        ),
        [(0.0, 0.0), (-0.5, -0.5 * 2.0**-54), (0.5, 0.5 * 2.0**-54)],
    ),
    "selu": (
        lambda t: F.selu(t),
        lambda v: mpmath.mpf(_SELU_SCALE)
        * (v if v > 0 else mpmath.mpf(_SELU_ALPHA) * (mpmath.exp(v) - 1)),
        [(0.0, 0.0), (-0.5, -0.5 * 2.0**-54), (0.5, 0.5 * 2.0**-54)],
    ),
}


@pytest.mark.parametrize("name", sorted(_KINK_CASES))
def test_elementwise_kinks(device, name):
    fn, ref, pts = _KINK_CASES[name]
    his = [h for h, _ in pts]
    los = [lo for _, lo in pts]
    x = _dd_from(his, los, device)
    got = fn(x)
    refs = [ref(v) for v in _mp(x)]
    _assert_close(got, refs)
    # Where the reference is exactly 0 (relu(0), softshrink inside the band,
    # ...), both DD words of the result must be exactly 0 -- no stray error
    # term may survive. _assert_close only checks the combined value == 0;
    # here we additionally pin hi and lo separately.
    # NOTE: for elu/celu/selu the zero at x==0 arises as alpha*(exp(0)-1), so
    # this is also an implicit assertion that exp((0,0)) == (1,0) exactly.
    # The pure-torch path guarantees it; a native exp that returned a nonzero
    # lo for exp(0) would (correctly) surface here.
    got_hi = got.hi.reshape(-1)
    got_lo = got.lo.reshape(-1)
    for i, r in enumerate(refs):
        if r == 0:
            assert got_hi[i].item() == 0.0
            assert got_lo[i].item() == 0.0


def test_relu6_saturation_exact(device):
    # At and beyond the upper clamp, relu6 must return exactly 6 (lo == 0),
    # regardless of the input's lo word.
    x = _dd_from([6.0, 6.5, 10.0], [2.0**-55, -(2.0**-55), 2.0**-54], device)
    r = F.relu6(x)
    assert (r.hi == 6.0).all()
    assert (r.lo == 0.0).all()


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


def test_softplus_threshold_boundary(device):
    # Boundary: the passthrough switch is a STRICT (beta*x).hi > threshold,
    # decided on the HI word alone (not the full DD value). At (beta*x).hi ==
    # threshold the smooth log(1+exp) branch runs; with a hi strictly above,
    # the input is returned bit for bit (lo included).
    thr = 20.0
    # beta = 1, so (beta*x).hi == x.hi. Give a nonzero lo to check both words.
    his = [thr, thr + 1e-9, thr - 1e-9]  # ==thr, hi just above, hi just below
    los = [thr * 2.0**-54, (thr + 1e-9) * 2.0**-54, (thr - 1e-9) * 2.0**-54]
    x = _dd_from(his, los, device)
    r = F.softplus(x, beta=1.0, threshold=thr)
    xm = _mp(x)
    # hi == thr: not > thr -> smooth branch (both words checked).
    _assert_close(DDTensor(r.hi[:1], r.lo[:1]), [_softplus(xm[0])])
    # hi just above thr: passthrough, returned verbatim in hi AND lo.
    assert r.hi[1].item() == x.hi[1].item() and r.lo[1].item() == x.lo[1].item()
    # hi just below thr: smooth branch.
    _assert_close(DDTensor(r.hi[2:], r.lo[2:]), [_softplus(xm[2])])


def test_softplus_beta(device):
    # The elementwise table only exercises beta == 1. With beta != 1 the impl
    # takes a different code path (scale in, divide out); verify it against
    # softplus(x; beta) = log(1 + exp(beta*x)) / beta below threshold.
    beta = 2.5
    x = _leaf((16,), 220, device, -2.0, 3.0)
    r = F.softplus(x, beta=beta, threshold=20.0)
    refs = [
        mpmath.log(1 + mpmath.exp(mpmath.mpf(beta) * v)) / mpmath.mpf(beta)
        for v in _mp(x)
    ]
    _assert_close(r, refs)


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
    # Full (no-dim) reductions over the whole tensor.
    _assert_close(torch.amax(x), [max(xm)])
    _assert_close(torch.amin(x), [min(xm)])
    _assert_close(x.mean(dim=1), [sum(r, mpmath.mpf(0)) / 6 for r in rows])
    _assert_close(x.mean(), [sum(xm, mpmath.mpf(0)) / 24])


def test_amax_amin_lexicographic_tie(device):
    # Boundary: amax/amin over a DD reduces lexicographically -- when two
    # entries share hi, the lo word breaks the tie. A plain-float64 reduction
    # (ignoring lo) would pick the wrong element here.
    hi = 1.5
    his = [hi, hi, hi, hi]
    los = [0.0, hi * 2.0**-54, -hi * 2.0**-54, hi * 2.0**-55]
    x = _dd_from(his, los, device)
    x = DDTensor(x.hi.reshape(1, 4), x.lo.reshape(1, 4))
    xm = _mp(x)
    _assert_close(torch.amax(x, dim=1), [max(xm)])
    _assert_close(torch.amin(x, dim=1), [min(xm)])
    # The winning entries carry a nonzero lo, so lo is genuinely load-bearing.
    amax = torch.amax(x, dim=1)
    assert amax.lo.reshape(-1)[0].item() == max(los)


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


def test_softmax_all_equal_row(device):
    # Boundary: a row of identical values must give the uniform distribution
    # exactly (1/n each, lo included) -- the max-shift makes every shifted
    # entry 0, exp 1, and the division exact.
    v = 1.25
    x = _dd_from([v] * 6, [v * 2.0**-54] * 6, device)
    x = DDTensor(x.hi.reshape(1, 6), x.lo.reshape(1, 6))
    r = F.softmax(x, dim=1)
    _assert_close(r, [mpmath.mpf(1) / 6] * 6)
    # log_softmax of an all-equal row is log(1/n) in every slot.
    lr = F.log_softmax(x, dim=1)
    _assert_close(lr, [mpmath.log(mpmath.mpf(1) / 6)] * 6, 2.0**-92)


def _masked_softmax_input(device):
    """A (3, 4) DD input: row 0 finite, row 1 partly -inf masked, row 2
    fully masked. Returns the DDTensor and the raw hi list.

    Built WITHOUT from_hilo normalization: two_sum(-inf, 0) produces a nan
    lo, which would corrupt the sentinel. Each finite (h, h*2**-54) is
    already normalized (|lo| < ulp(h)/2) and (-inf, 0) is the exact intended
    -inf DD, so a direct construction is correct here.
    """
    ninf = float("-inf")
    his = [
        0.5,
        -1.0,
        2.0,
        0.25,  # finite
        1.0,
        ninf,
        -0.5,
        ninf,  # two masked
        ninf,
        ninf,
        ninf,
        ninf,  # fully masked
    ]
    los = [0.0 if h == ninf else h * 2.0**-54 for h in his]
    hi = torch.tensor(his, dtype=torch.float64, device=device).reshape(3, 4)
    lo = torch.tensor(los, dtype=torch.float64, device=device).reshape(3, 4)
    return DDTensor(hi, lo), his


def test_softmax_masked_neg_inf(device):
    # Boundary/degenerate: -inf entries are masking sentinels that must
    # contribute an EXACT zero probability, and a fully-masked row yields
    # nan (matching torch's 0/0). Unmasked entries form a proper softmax
    # over just the finite members of their row.
    x, his = _masked_softmax_input(device)
    r = F.softmax(x, dim=1)
    xm = _mp(x)  # exact hi+lo values (finite rows); -inf stays -inf
    rvals = _mp(r)

    def row_softmax(vals):
        finite = [v for v in vals if v != mpmath.mpf("-inf")]
        m = max(finite)
        exps = [
            mpmath.exp(v - m) if v != mpmath.mpf("-inf") else mpmath.mpf(0)
            for v in vals
        ]
        s = sum(exps, mpmath.mpf(0))
        return [e / s for e in exps]

    # Row 0: fully finite proper softmax.
    _assert_close(DDTensor(r.hi[0], r.lo[0]), row_softmax(xm[0:4]))
    # Row 1: masked slots are EXACTLY zero (both words), the rest a softmax
    # over the two finite entries.
    ref1 = row_softmax(xm[4:8])
    got1 = rvals[4:8]
    for k, (g, rf) in enumerate(zip(got1, ref1)):
        if his[4 + k] == float("-inf"):
            assert g == 0
            assert r.hi[1, k].item() == 0.0 and r.lo[1, k].item() == 0.0
        else:
            assert abs(float((g - rf) / rf)) <= TOL
    # Row 2: fully masked -> every output is nan.
    assert torch.isnan(r.hi[2]).all()


def test_log_softmax_masked_neg_inf(device):
    # log_softmax must reproduce the -inf sentinels verbatim in the masked
    # slots (log 0 = -inf) and give the correct log-probabilities elsewhere.
    x, his = _masked_softmax_input(device)
    lr = F.log_softmax(x, dim=1)
    xm = _mp(x)

    def row_logsm(vals):
        finite = [v for v in vals if v != mpmath.mpf("-inf")]
        m = max(finite)
        s = sum(mpmath.exp(v - m) for v in finite)
        out = []
        for v in vals:
            out.append(
                mpmath.mpf("-inf") if v == mpmath.mpf("-inf") else v - m - mpmath.log(s)
            )
        return out

    ref1 = row_logsm(xm[4:8])
    for k in range(4):
        if his[4 + k] == float("-inf"):
            assert lr.hi[1, k].item() == float("-inf")
            assert lr.lo[1, k].item() == 0.0
        else:
            got = mpmath.mpf(lr.hi[1, k].item()) + mpmath.mpf(lr.lo[1, k].item())
            assert abs(float((got - ref1[k]) / ref1[k])) <= 2.0**-92
    # Row 0 (finite) is an ordinary log_softmax.
    ref0 = row_logsm(xm[0:4])
    _assert_close(DDTensor(lr.hi[0], lr.lo[0]), ref0, 2.0**-92)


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
    # x is drawn from [1, 2] so scaled.hi is never 0: hi==0 iff dropped.
    assert (x.hi != 0).all()
    kept = ~zero
    # Dropped elements: both words exactly 0. Kept elements: both words
    # exactly equal to x/(1-p). Verify hi AND lo per element with the same
    # mask (the previous version reduced the lo check with a stray .all()
    # and never checked kept lo against scaled.lo).
    assert (r.hi[zero] == 0).all() and (r.lo[zero] == 0).all()
    assert (r.hi[kept] == scaled.hi[kept]).all()
    assert (r.lo[kept] == scaled.lo[kept]).all()
    # scaled.lo is nonzero for this data, so the kept-lo check is not vacuous.
    assert (scaled.lo[kept] != 0).any()
    frac = zero.double().mean().item()
    assert 0.3 < frac < 0.7


def test_dropout_p0_p1(device):
    # Boundary: p=0 in training is the exact identity; p=1 zeroes everything.
    x = _leaf((128,), 179, device, 1.0, 2.0)
    r0 = F.dropout(x, p=0.0, training=True)
    assert (r0.hi == x.hi).all() and (r0.lo == x.lo).all()
    r1 = F.dropout(x, p=1.0, training=True)
    assert (r1.hi == 0).all() and (r1.lo == 0).all()
    # p=1 in eval mode is still the identity (training=False short-circuits).
    r1e = F.dropout(x, p=1.0, training=False)
    assert (r1e.hi == x.hi).all() and (r1e.lo == x.lo).all()


# ------------------------------------------------------- tranche 2: erf/gelu


def test_erf_erfc(device):
    x = _leaf((48,), 180, device, -12.0, 12.0)
    _assert_close(torch.erf(x), [mpmath.erf(v) for v in _mp(x)], 2.0**-99)
    _assert_close(torch.erfc(x), [mpmath.erfc(v) for v in _mp(x)], 2.0**-96)


def test_erf_erfc_band_boundaries(device):
    # Boundary: the DD erf/erfc implementation switches algorithms at
    # |x| = 1.0 (Taylor <-> erfcx-Chebyshev) and |x| = 2.5 (Chebyshev <->
    # continued fraction). Drive both bands exactly and just either side,
    # on both signs, with a nonzero lo so the low word crosses the pivot.
    pivots = []
    for p in (0.0, 1.0, -1.0, 2.5, -2.5):
        pivots.extend(_bracket(p))
    his = [h for h, _ in pivots]
    los = [lo for _, lo in pivots]
    x = _dd_from(his, los, device)
    xm = _mp(x)
    # erf(0) is exactly 0; the continuity across each band boundary means the
    # relative error must stay at DD level regardless of which branch runs.
    _assert_close(torch.erf(x), [mpmath.erf(v) for v in xm], 2.0**-99)
    _assert_close(torch.erfc(x), [mpmath.erfc(v) for v in xm], 2.0**-96)


def test_erfc_large_underflow(device):
    # Boundary: for large x, erfc underflows through exp to an exact 0, and
    # erf saturates to exactly 1 (lo == 0). erfc(-large) saturates to 2.
    x = _dd_from([30.0, 40.0, -30.0], None, device)
    ec = torch.erfc(x)
    # erfc(30) ~ 1e-393: below the smallest subnormal -> exact 0.
    assert ec.hi[0].item() == 0.0 and ec.lo[0].item() == 0.0
    assert ec.hi[1].item() == 0.0 and ec.lo[1].item() == 0.0
    # erfc(-30) = 2 - erfc(30) = 2 exactly.
    assert ec.hi[2].item() == 2.0 and ec.lo[2].item() == 0.0
    er = torch.erf(x)
    assert er.hi[0].item() == 1.0 and er.lo[0].item() == 0.0
    assert er.hi[2].item() == -1.0 and er.lo[2].item() == 0.0


def test_gelu_exact(device):
    x = _leaf((32,), 181, device)
    r = F.gelu(x)
    refs = [mpmath.mpf(0.5) * v * (1 + mpmath.erf(v / mpmath.sqrt(2))) for v in _mp(x)]
    _assert_close(r, refs, 2.0**-97)


def test_activations_at_zero(device):
    # Boundary: activations that vanish at x == 0 must return an exact 0
    # (both DD words). The odd-symmetric / product-with-x forms make this a
    # meaningful exactness check that random leaves in [-3, 3] never hit.
    x = _dd_from([0.0], None, device)
    for fn in (
        lambda t: F.silu(t),
        lambda t: F.mish(t),
        lambda t: F.gelu(t),
        lambda t: F.gelu(t, approximate="tanh"),
        lambda t: F.softsign(t),
        lambda t: F.tanhshrink(t),
        lambda t: F.hardswish(t),
    ):
        r = fn(x)
        assert r.hi[0].item() == 0.0, fn
        assert r.lo[0].item() == 0.0, fn
    # Activations with a known nonzero value at 0: check against the formula.
    _assert_close(torch.sigmoid(x), [mpmath.mpf(0.5)])
    _assert_close(F.softplus(x), [mpmath.log(2)])
    _assert_close(F.logsigmoid(x), [-mpmath.log(2)])
    _assert_close(F.hardsigmoid(x), [mpmath.mpf(0.5)])


def test_clamp(device):
    x = _leaf((32,), 182, device)
    r = torch.clamp(x, -1.0, 1.5)
    refs = [min(max(v, mpmath.mpf(-1.0)), mpmath.mpf(1.5)) for v in _mp(x)]
    _assert_close(r, refs)


def test_clamp_boundary(device):
    # Boundary: clamp switches on DD-lexicographic lt/gt. At a bound exactly
    # (lo 0) the value is kept; a lo just past the bound clamps to it. Also
    # exercise min-only and max-only clamps.
    lo_b, hi_b = -1.0, 1.5
    pts = _bracket(lo_b) + _bracket(hi_b)
    his = [h for h, _ in pts]
    los = [lw for _, lw in pts]
    x = _dd_from(his, los, device)
    xm = _mp(x)
    _assert_close(
        torch.clamp(x, lo_b, hi_b),
        [min(max(v, mpmath.mpf(lo_b)), mpmath.mpf(hi_b)) for v in xm],
    )
    _assert_close(torch.clamp(x, min=lo_b), [max(v, mpmath.mpf(lo_b)) for v in xm])
    _assert_close(torch.clamp(x, max=hi_b), [min(v, mpmath.mpf(hi_b)) for v in xm])
    # When kept vs clamped to the bound, the clamped result must be the exact
    # bound (lo == 0). Point index 2 is (hi_b bound + positive lo) -> clamps.
    r = torch.clamp(x, lo_b, hi_b)
    # last bracket's "just above hi_b" entry clamps to exactly hi_b.
    above_hi = 5  # _bracket(hi_b) is pts[3:6]; index 5 == (hi_b, +lo)
    assert r.hi.reshape(-1)[above_hi].item() == hi_b
    assert r.lo.reshape(-1)[above_hi].item() == 0.0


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
                    (v - rmm[c]) / mpmath.sqrt(rvm[c] + mpmath.mpf(1e-5)) * wm[c]
                    + bm[c]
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
            vals = [
                xm[n * 12 + (g * 2 + cc) * 3 + k] for cc in range(2) for k in range(3)
            ]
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
    # Missing reduction: huber sum (parity with smooth_l1 mean/sum coverage).
    _assert_close(F.huber_loss(x, y, reduction="sum"), [sum(hub, mpmath.mpf(0))])
    _assert_close(
        F.l1_loss(x, y, reduction="sum"), [sum(abs(a - b) for a, b in zip(xm, ym))]
    )


def test_smooth_l1_huber_boundary(device):
    # Boundary: |diff| exactly at beta/delta. smooth_l1 switches with a
    # STRICT '<' (so |d|==beta uses the LINEAR branch); huber switches with
    # '<=' (so |d|==delta uses the QUADRATIC branch). Straddle the pivot with
    # a nonzero lo and compare against the same piecewise formula.
    beta = 1.0
    his = [beta, beta, beta, -beta, 0.5 * beta, 2.0 * beta]
    los = [0.0, beta * 2.0**-54, -beta * 2.0**-54, 0.0, 0.0, 0.0]
    x = _dd_from(his, los, device)
    y = _dd_from([0.0] * 6, None, device)
    bm = mpmath.mpf(beta)
    xm = _mp(x)

    sl1 = [(d * d) / (2 * bm) if abs(d) < bm else abs(d) - bm / 2 for d in xm]
    _assert_close(F.smooth_l1_loss(x, y, reduction="none", beta=beta), sl1)
    dl = mpmath.mpf(beta)
    hub = [(d * d) / 2 if abs(d) <= dl else dl * (abs(d) - dl / 2) for d in xm]
    _assert_close(F.huber_loss(x, y, reduction="none", delta=beta), hub)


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


def test_kl_div_reductions(device):
    # Reduction edges: 'sum' totals every element, 'mean' divides by numel,
    # 'batchmean' divides by the batch size (rows) -- these differ, and
    # 'mean' vs 'batchmean' is a classic KL-div pitfall.
    x = _leaf((4, 6), 198, device, -3.0, -0.1)
    t = _leaf((4, 6), 199, device, 0.05, 1.0)
    xm, tm = _mp(x), _mp(t)
    terms = [tv * (mpmath.log(tv) - v) for v, tv in zip(xm, tm)]
    total = sum(terms, mpmath.mpf(0))
    _assert_close(F.kl_div(x, t, reduction="sum"), [total], 2.0**-90)
    _assert_close(F.kl_div(x, t, reduction="mean"), [total / 24], 2.0**-90)
    _assert_close(F.kl_div(x, t, reduction="batchmean"), [total / 4], 2.0**-90)


def test_bce_reductions(device):
    # Reduction edges for a loss that routes through the DD _reduce_loss
    # helper: verify mean and sum against the elementwise reference.
    x = _leaf((24,), 206, device, 0.05, 0.95)
    t = _leaf((24,), 207, device, 0.0, 1.0)
    xm, tm = _mp(x), _mp(t)
    terms = [
        -(tv * mpmath.log(v) + (1 - tv) * mpmath.log(1 - v)) for v, tv in zip(xm, tm)
    ]
    _assert_close(
        F.binary_cross_entropy(x, t, reduction="sum"),
        [sum(terms, mpmath.mpf(0))],
        2.0**-90,
    )
    _assert_close(
        F.binary_cross_entropy(x, t, reduction="mean"),
        [sum(terms, mpmath.mpf(0)) / 24],
        2.0**-90,
    )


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
    _assert_close(
        F.gaussian_nll_loss(x, t, var, full=False, reduction="none"), refs, 2.0**-90
    )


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
    refs = [(1 - tv) * v + mpmath.log(1 + mpmath.exp(-v)) for v, tv in zip(xm, tm)]
    _assert_close(
        F.binary_cross_entropy_with_logits(x, t, reduction="none"), refs, 2.0**-90
    )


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


def test_nll_mean_reduction_weighted(device):
    # Reduction edge: weighted mean divides by the SUM OF WEIGHTS of the
    # selected classes, not by the sample count.
    x = _leaf((5, 4), 211, device)
    logp = F.log_softmax(x, dim=1)
    target = torch.tensor([0, 3, 1, 1, 2], device=device)
    w = _leaf((4,), 212, device, 0.5, 1.5)
    lm, wm = _mp(logp), _mp(w)
    tl = target.cpu().tolist()
    num = sum(-wm[t] * lm[i * 4 + t] for i, t in enumerate(tl))
    den = sum(wm[t] for t in tl)
    _assert_close(F.nll_loss(logp, target, w, reduction="mean"), [num / den], 2.0**-90)


def test_nll_ignore_index(device):
    # Boundary/degenerate: ignore_index entries contribute exactly 0 to the
    # loss AND 0 to the weight normalizer. With reduction="none" the ignored
    # slot is exactly 0 (both words); with mean it drops from both sums.
    x = _leaf((5, 4), 240, device)
    logp = F.log_softmax(x, dim=1)
    target = torch.tensor([0, 3, 1, 1, 2], device=device)
    w = _leaf((4,), 241, device, 0.5, 1.5)
    lm, wm = _mp(logp), _mp(w)
    tl = target.cpu().tolist()
    ignore = 1  # ignore class label 1 (samples at index 2 and 3)

    none = F.nll_loss(logp, target, w, reduction="none", ignore_index=ignore)
    refs = [
        mpmath.mpf(0) if t == ignore else -wm[t] * lm[i * 4 + t]
        for i, t in enumerate(tl)
    ]
    _assert_close(none, refs, 2.0**-90)
    # Ignored slots are exact zeros.
    for i, t in enumerate(tl):
        if t == ignore:
            assert none.hi.reshape(-1)[i].item() == 0.0
            assert none.lo.reshape(-1)[i].item() == 0.0

    num = sum(
        mpmath.mpf(0) if t == ignore else -wm[t] * lm[i * 4 + t]
        for i, t in enumerate(tl)
    )
    den = sum(mpmath.mpf(0) if t == ignore else wm[t] for t in tl)
    _assert_close(
        F.nll_loss(logp, target, w, reduction="mean", ignore_index=ignore),
        [num / den],
        2.0**-90,
    )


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
