"""DDTensor subclass tests.

The subclass is plumbing: every operation must produce bit-identical hi/lo
to the functional core API, while looking like a regular torch.Tensor.
"""

import mpmath
import pytest
import torch

from torch_dd import DDTensor, core, tensor
from torch_dd.core import _DD

from helpers import dd_to_mp, rand_dd


def wrap(p, requires_grad=False):
    return DDTensor.from_hilo(p.hi, p.lo, requires_grad=requires_grad)


def make_pair(n, seed, device):
    gen = torch.Generator().manual_seed(seed)
    return rand_dd(n, gen, -50, 50, device), rand_dd(n, gen, -50, 50, device)


def assert_bitequal(t, ref):
    __tracebackhide__ = True
    assert isinstance(t, DDTensor)
    assert (t.hi == ref.hi).all() and (t.lo == ref.lo).all()


# ---------------------------------------------------------------- basics


def test_construction():
    t = tensor([1.5, 2.5])
    assert isinstance(t, DDTensor)
    assert t.dtype == torch.float64
    assert t.shape == (2,)
    assert (t.hi == torch.tensor([1.5, 2.5], dtype=torch.float64)).all()
    assert (t.lo == 0).all()


def test_construction_from_tensor_copies():
    src = torch.tensor([1.0, 2.0], dtype=torch.float64)
    t = tensor(src)
    src[0] = 99.0
    assert t.hi[0] == 1.0


def test_construction_rejects_int():
    with pytest.raises(TypeError):
        tensor(torch.tensor([1, 2]))


def test_from_hilo_normalizes(device):
    hi = torch.ones(2, dtype=torch.float64, device=device)
    lo = torch.full_like(hi, 2.0)
    t = DDTensor.from_hilo(hi, lo)
    assert (t.hi == 3.0).all() and (t.lo == 0).all()


def test_repr():
    t = tensor([1.0])
    assert "DDTensor" in repr(t)


def test_item(device):
    # 正常系: item() returns the float64 value as a Python float
    v = tensor(3.5, device=device).item()
    assert isinstance(v, float) and v == 3.5
    assert tensor(0.0, device=device).item() == 0.0
    assert tensor(-2.25, device=device).item() == -2.25
    # float(x) and tolist() go through the same _local_scalar_dense path
    assert float(tensor(7.0, device=device)) == 7.0


def test_item_collapses_pair(device):
    # 境界値: a nonzero lo below hi's ulp — item() returns fl(hi + lo) == hi
    x = DDTensor.from_hilo(
        torch.tensor(1.0, dtype=torch.float64, device=device),
        torch.tensor(2.0**-60, dtype=torch.float64, device=device),
    )
    assert x.item() == 1.0 == x.hi.item()
    # a genuine DD (pi) still collapses to its correctly rounded hi word
    pi = DDTensor.from_hilo(
        torch.tensor(3.141592653589793, dtype=torch.float64, device=device),
        torch.tensor(1.2246467991473532e-16, dtype=torch.float64, device=device),
    )
    assert pi.item() == pi.hi.item()
    # a single-element (non-0-dim) tensor is also accepted
    assert tensor([2.5], device=device).item() == 2.5


def test_item_multielement_raises(device):
    # 異常系: item() is only defined for a one-element tensor
    with pytest.raises(RuntimeError):
        tensor([1.0, 2.0], device=device).item()


# ---------------------------------------------------------------- arithmetic


def test_binary_ops_match_core(device):
    x, y = make_pair(64, 40, device)
    xt, yt = wrap(x), wrap(y)
    assert_bitequal(xt + yt, core.add(x, y))
    assert_bitequal(xt - yt, core.sub(x, y))
    assert_bitequal(xt * yt, core.mul(x, y))
    assert_bitequal(xt / yt, core.div(x, y))
    assert_bitequal(-xt, core.neg(x))
    assert_bitequal(torch.abs(xt), core.abs(x))
    assert_bitequal(torch.sqrt(torch.abs(xt)), core.sqrt(core.abs(x)))


def test_scalar_operands(device):
    x, _ = make_pair(64, 41, device)
    xt = wrap(x)
    two = core.from_tensor(torch.full((), 2.0, dtype=torch.float64, device=device))
    assert_bitequal(xt + 2, core.add(x, two))
    assert_bitequal(2 + xt, core.add(two, x))
    assert_bitequal(xt - 2, core.sub(x, two))
    assert_bitequal(2 - xt, core.sub(two, x))
    assert_bitequal(xt * 2, core.mul(x, two))
    assert_bitequal(2 * xt, core.mul(two, x))
    assert_bitequal(xt / 2, core.div(x, two))
    assert_bitequal(2 / xt, core.div(two, x))


def test_plain_tensor_operands(device):
    x, _ = make_pair(64, 42, device)
    xt = wrap(x)
    gen = torch.Generator().manual_seed(43)
    p = (torch.rand(64, generator=gen, dtype=torch.float64) + 0.5).to(device)
    pd = core.from_tensor(p)
    assert_bitequal(xt + p, core.add(x, pd))
    assert_bitequal(p + xt, core.add(pd, x))
    assert_bitequal(xt * p, core.mul(x, pd))
    assert_bitequal(p / xt, core.div(pd, x))


def test_f32_operand_raises(device):
    x, _ = make_pair(4, 44, device)
    xt = wrap(x)
    with pytest.raises(TypeError):
        xt + torch.ones(4, dtype=torch.float32, device=device)


def test_comparisons(device):
    x, y = make_pair(64, 45, device)
    xt, yt = wrap(x), wrap(y)
    for op, ref in [
        (torch.eq, core.eq),
        (torch.ne, core.ne),
        (torch.lt, core.lt),
        (torch.le, core.le),
        (torch.gt, core.gt),
        (torch.ge, core.ge),
    ]:
        r = op(xt, yt)
        assert not isinstance(r, DDTensor)
        assert r.dtype == torch.bool
        assert (r == ref(x, y)).all()


# ---------------------------------------------------------------- reductions


def test_sum_matches_core(device):
    x, _ = make_pair(300, 46, device)
    xt = wrap(x)
    assert_bitequal(torch.sum(xt), core.sum(x))
    assert torch.sum(xt).shape == ()
    m = core._DD(x.hi.reshape(30, 10), x.lo.reshape(30, 10))
    mt = wrap(m)
    assert_bitequal(mt.sum(dim=1), core.sum(m, dim=1))
    assert_bitequal(mt.sum(dim=0, keepdim=True), core.sum(m, dim=0, keepdim=True))


def test_mm_matches_core(device):
    x, y = make_pair(6 * 5, 47, device)
    a = core._DD(x.hi.reshape(6, 5), x.lo.reshape(6, 5))
    b = core._DD(y.hi[:15].reshape(5, 3), y.lo[:15].reshape(5, 3))
    at, bt = wrap(a), wrap(b)
    assert_bitequal(at @ bt, core.mm(a, b))
    assert (at @ bt).shape == (6, 3)


# ---------------------------------------------------------------- shape ops


def test_shape_ops(device):
    x, y = make_pair(64, 48, device)
    xt, yt = wrap(x), wrap(y)
    r = xt.reshape(8, 8)
    assert_bitequal(r, core._DD(x.hi.reshape(8, 8), x.lo.reshape(8, 8)))
    tr = r.transpose(0, 1)
    assert_bitequal(tr, core._DD(x.hi.reshape(8, 8).T, x.lo.reshape(8, 8).T))
    sl = xt[3:10]
    assert_bitequal(sl, core._DD(x.hi[3:10], x.lo[3:10]))
    el = xt[5]
    assert el.shape == () and el.hi == x.hi[5] and el.lo == x.lo[5]
    c = torch.cat([xt, yt])
    assert_bitequal(c, core._DD(torch.cat([x.hi, y.hi]), torch.cat([x.lo, y.lo])))


def test_device_move(device):
    x, _ = make_pair(8, 49, "cpu")
    xt = wrap(x)
    moved = xt.to(device)
    assert isinstance(moved, DDTensor)
    assert moved.hi.device.type == device
    assert (moved.hi.cpu() == x.hi).all() and (moved.lo.cpu() == x.lo).all()


def test_detach_clone(device):
    x, _ = make_pair(8, 50, device)
    xt = wrap(x, requires_grad=True)
    d = xt.detach()
    assert isinstance(d, DDTensor) and not d.requires_grad
    assert_bitequal(d, x)
    c = xt.clone()
    assert_bitequal(c, x)


# ---------------------------------------------------------------- autograd


def test_autograd_mul_sum(device):
    x, y = make_pair(64, 51, device)
    xt = wrap(x, requires_grad=True)
    yt = wrap(y)
    z = (xt * yt).sum()
    z.backward()
    # d/dx sum(x*y) = y, and DD multiplication by exact 1.0 is exact.
    assert_bitequal(xt.grad, y)


def test_autograd_square(device):
    x, _ = make_pair(64, 52, device)
    xt = wrap(x, requires_grad=True)
    (xt * xt).sum().backward()
    # Doubling is exact in DD, so the gradient 2x is bit-exact.
    assert_bitequal(xt.grad, core.add(x, x))


def test_autograd_sqrt(device):
    x, _ = make_pair(64, 53, device)
    x = core.abs(x)
    xt = wrap(x, requires_grad=True)
    torch.sqrt(xt).sum().backward()
    grad = xt.grad
    assert isinstance(grad, DDTensor)
    refs = [1 / (2 * mpmath.sqrt(v)) for v in dd_to_mp(x)]
    vals = dd_to_mp(core._DD(grad.hi, grad.lo))
    for v, r in zip(vals, refs):
        assert abs((v - r) / r) < 2.0**-95


def test_autograd_div(device):
    x, y = make_pair(64, 54, device)
    xt = wrap(x, requires_grad=True)
    yt = wrap(y, requires_grad=True)
    (xt / yt).sum().backward()
    x_refs = [1 / b for b in dd_to_mp(y)]
    y_refs = [-a / (b * b) for a, b in zip(dd_to_mp(x), dd_to_mp(y))]
    for grad, refs in [(xt.grad, x_refs), (yt.grad, y_refs)]:
        vals = dd_to_mp(core._DD(grad.hi, grad.lo))
        for v, r in zip(vals, refs):
            assert abs((v - r) / r) < 2.0**-95


def test_autograd_mm(device):
    x, y = make_pair(3 * 4, 55, device)
    a = wrap(core._DD(x.hi.reshape(3, 4), x.lo.reshape(3, 4)), requires_grad=True)
    b = wrap(core._DD(y.hi.reshape(4, 3), y.lo.reshape(4, 3)), requires_grad=True)
    (a @ b).sum().backward()
    assert isinstance(a.grad, DDTensor) and a.grad.shape == (3, 4)
    assert isinstance(b.grad, DDTensor) and b.grad.shape == (4, 3)
    # d/dA sum(AB) has rows equal to the column sums of B^T (= row sums of B).
    row_sums = core.sum(core._DD(y.hi.reshape(4, 3), y.lo.reshape(4, 3)), dim=1)
    for i in range(3):
        row = core._DD(a.grad.hi[i], a.grad.lo[i])
        vals = dd_to_mp(row)
        refs = dd_to_mp(row_sums)
        for v, r in zip(vals, refs):
            assert abs((v - r) / r) < 2.0**-95


def test_dtype_conversion_leaves_dd(device):
    # An explicit dtype!=float64 is an explicit request to leave DD
    # precision: the result is a plain tensor of that dtype (hi rounded).
    x, _ = make_pair(16, 60, device)
    xt = wrap(x)
    f32 = xt.float()
    assert type(f32) is torch.Tensor and f32.dtype == torch.float32
    assert (f32 == x.hi.float()).all()
    f16 = xt.to(torch.float16)
    assert type(f16) is torch.Tensor and f16.dtype == torch.float16
    s = torch.sum(xt, dtype=torch.float32)
    assert type(s) is torch.Tensor and s.dtype == torch.float32
    assert s == x.hi.to(torch.float32).sum()
    m = xt.mean(dtype=torch.float32)
    assert type(m) is torch.Tensor and m.dtype == torch.float32
    e = xt.new_empty((2, 3), dtype=torch.float32)
    assert type(e) is torch.Tensor and e.dtype == torch.float32
    # dtype=float64 stays in DD.
    assert isinstance(xt.to(torch.float64), DDTensor)
    assert isinstance(torch.sum(xt, dtype=torch.float64), DDTensor)
