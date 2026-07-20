"""DDTensor: a torch.Tensor wrapper subclass computing in double-double.

Pattern: a ``__torch_dispatch__`` wrapper subclass holding two float64
tensors (hi, lo). Autograd runs *above* the dispatch layer on the wrapper,
so the standard aten derivative formulas are recorded unchanged, while
every primitive they execute is redirected here into the DD functional
core. Gradients therefore flow in full DD precision and come out as
DDTensors.

The wrapper reports dtype float64: PyTorch has no way to register a custom
dtype, so float64 is the closest honest description of the outer metadata.
"""

from typing import Any, Callable

import torch
from torch import Tensor
from torch.utils._pytree import tree_map

from . import core, mathfn
from .core import DD

aten = torch.ops.aten

_HANDLERS: dict[Any, Callable] = {}


class DDTensor(torch.Tensor):
    _hi: Tensor
    _lo: Tensor

    @staticmethod
    def __new__(cls, hi: Tensor, lo: Tensor, requires_grad: bool = False):
        if hi.dtype != torch.float64 or lo.dtype != torch.float64:
            raise TypeError("DDTensor components must be float64 tensors")
        return torch.Tensor._make_wrapper_subclass(
            cls,
            hi.size(),
            strides=hi.stride(),
            storage_offset=hi.storage_offset(),
            dtype=hi.dtype,
            layout=hi.layout,
            device=hi.device,
            requires_grad=requires_grad,
        )

    def __init__(self, hi: Tensor, lo: Tensor, requires_grad: bool = False):
        super().__init__()
        self._hi = hi
        self._lo = lo

    __torch_function__ = torch._C._disabled_torch_function_impl

    @property
    def hi(self) -> Tensor:
        """High (leading) float64 component."""
        return self._hi

    @property
    def lo(self) -> Tensor:
        """Low (error) float64 component."""
        return self._lo

    @classmethod
    def from_hilo(cls, hi: Tensor, lo: Tensor, requires_grad: bool = False):
        """Build a DDTensor representing hi + lo (normalized on entry)."""
        pair = core.from_hilo(hi, lo)
        return cls(pair.hi, pair.lo, requires_grad=requires_grad)

    def __repr__(self, *, tensor_contents=None):
        return f"DDTensor(hi={self._hi}, lo={self._lo})"

    def __tensor_flatten__(self):
        return ["_hi", "_lo"], None

    @staticmethod
    def __tensor_unflatten__(inner_tensors, meta, outer_size, outer_stride):
        return DDTensor(inner_tensors["_hi"], inner_tensors["_lo"])

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        handler = _HANDLERS.get(func.overloadpacket)
        if handler is None:
            raise NotImplementedError(f"DDTensor does not support {func} yet")
        return handler(func, args, kwargs)


def ddtensor(data, *, device=None, requires_grad: bool = False) -> DDTensor:
    """Create a DDTensor (lo = 0) from array-like data or a floating tensor."""
    if isinstance(data, DDTensor):
        return DDTensor(
            data._hi.clone(), data._lo.clone(), requires_grad=requires_grad
        )
    t = torch.as_tensor(data, device=device)
    if not t.dtype.is_floating_point:
        raise TypeError(f"expected floating-point data (got: {t.dtype})")
    hi = t.detach().to(dtype=torch.float64, copy=True)
    return DDTensor(hi, torch.zeros_like(hi), requires_grad=requires_grad)


# ---------------------------------------------------------------- helpers


def _wrap(pair: DD) -> DDTensor:
    return DDTensor(pair.hi, pair.lo)


def _find_dd(args) -> DDTensor:
    for a in args:
        if isinstance(a, DDTensor):
            return a
    raise TypeError("expected at least one DDTensor operand")


def _promote(v, like: DDTensor) -> DD:
    """Convert an operand (DDTensor, float64 tensor, or Python number) to DD."""
    if isinstance(v, DDTensor):
        return DD(v._hi, v._lo)
    if isinstance(v, Tensor):
        if v.dtype != torch.float64:
            # Integer/bool operands promote exactly (torch promotion rules);
            # float dtypes below f64 would silently lose precision, so they
            # must be converted explicitly.
            if v.dtype in (
                torch.bool,
                torch.uint8,
                torch.int8,
                torch.int16,
                torch.int32,
                torch.int64,
            ):
                v = v.to(torch.float64)
            else:
                raise TypeError(
                    f"cannot mix DDTensor with a {v.dtype} tensor; convert it explicitly"
                )
        hi = v
        if hi.device != like._hi.device and hi.dim() == 0:
            # Python scalars arrive as wrapped 0-dim CPU tensors.
            hi = hi.to(like._hi.device)
        return DD(hi, torch.zeros_like(hi))
    if isinstance(v, (bool, int, float)):
        hi = torch.full((), float(v), dtype=torch.float64, device=like._hi.device)
        return DD(hi, torch.zeros_like(hi))
    raise TypeError(f"unsupported operand type for DDTensor: {type(v)}")


# ---------------------------------------------------------------- handlers


def _binary(core_fn):
    def handler(func, args, kwargs):
        if kwargs.get("alpha", 1) != 1:
            raise NotImplementedError("alpha != 1 is not supported")
        if kwargs.get("rounding_mode") is not None:
            raise NotImplementedError("rounding_mode is not supported")
        like = _find_dd(args[:2])
        return _wrap(core_fn(_promote(args[0], like), _promote(args[1], like)))

    return handler


def _unary(core_fn):
    def handler(func, args, kwargs):
        x = args[0]
        return _wrap(core_fn(DD(x._hi, x._lo)))

    return handler


def _compare(core_fn):
    def handler(func, args, kwargs):
        like = _find_dd(args[:2])
        return core_fn(_promote(args[0], like), _promote(args[1], like))

    return handler


def _sum(func, args, kwargs):
    x = args[0]
    dtype = kwargs.get("dtype")
    if dtype not in (None, torch.float64):
        # Explicit dtype: torch semantics (cast, then reduce) on a plain tensor.
        return func(x._hi.to(dtype), *args[1:],
                    **{k: v for k, v in kwargs.items() if k != "dtype"})
    pair = DD(x._hi, x._lo)
    dims = args[1] if len(args) > 1 else None
    keepdim = args[2] if len(args) > 2 else kwargs.get("keepdim", False)
    if dims is None:
        return _wrap(core.sum(pair))
    if isinstance(dims, int):
        dims = [dims]
    norm = sorted({d % x._hi.dim() for d in dims}, reverse=True)
    for d in norm:
        pair = core.sum(pair, dim=d, keepdim=True)
    if not keepdim:
        for d in norm:
            pair = DD(pair.hi.squeeze(d), pair.lo.squeeze(d))
    return _wrap(pair)


def _mm(func, args, kwargs):
    like = _find_dd(args[:2])
    return _wrap(core.mm(_promote(args[0], like), _promote(args[1], like)))


def _reciprocal(func, args, kwargs):
    x = args[0]
    one = torch.ones_like(x._hi)
    return _wrap(core.div(DD(one, torch.zeros_like(one)), DD(x._hi, x._lo)))


def _sgn(func, args, kwargs):
    x = args[0]
    # For a normalized DD the sign is carried entirely by hi (and the sign
    # of an exact DD sign value has lo = 0).
    hi = torch.sgn(x._hi)
    return DDTensor(hi, torch.zeros_like(hi))


def _passthrough(func, args, kwargs):
    """Apply a purely structural op to hi and lo independently."""

    def component(get):
        def unwrap(v):
            return get(v) if isinstance(v, DDTensor) else v

        return func(*tree_map(unwrap, args), **tree_map(unwrap, kwargs))

    return DDTensor(component(lambda t: t._hi), component(lambda t: t._lo))


def _to_copy(func, args, kwargs):
    x = args[0]
    dtype = kwargs.get("dtype")
    if dtype not in (None, torch.float64):
        # An explicit non-float64 dtype is an explicit request to leave DD
        # precision: return a plain tensor (hi carries the rounded value).
        return func(x._hi, **{k: v for k, v in kwargs.items()})
    passed = {k: v for k, v in kwargs.items() if k != "dtype"}
    return DDTensor(func(x._hi, **passed), func(x._lo, **passed))


def _zeros_like(func, args, kwargs):
    zero = torch.zeros_like(args[0]._hi)
    return DDTensor(zero, torch.zeros_like(zero))


def _ones_like(func, args, kwargs):
    x = args[0]
    return DDTensor(torch.ones_like(x._hi), torch.zeros_like(x._hi))


_HANDLERS[aten.add] = _binary(core.add)
_HANDLERS[aten.sub] = _binary(core.sub)
_HANDLERS[aten.rsub] = _binary(lambda x, y: core.sub(y, x))
_HANDLERS[aten.mul] = _binary(core.mul)
_HANDLERS[aten.div] = _binary(core.div)
_HANDLERS[aten.neg] = _unary(core.neg)
_HANDLERS[aten.reciprocal] = _reciprocal
_HANDLERS[aten.abs] = _unary(core.abs)
_HANDLERS[aten.sqrt] = _unary(core.sqrt)
_HANDLERS[aten.sgn] = _sgn
_HANDLERS[aten.sign] = _sgn
_HANDLERS[aten.exp] = _unary(mathfn.exp)
_HANDLERS[aten.log] = _unary(mathfn.log)
_HANDLERS[aten.sin] = _unary(mathfn.sin)
_HANDLERS[aten.cos] = _unary(mathfn.cos)
_HANDLERS[aten.tan] = _unary(mathfn.tan)
_HANDLERS[aten.sinh] = _unary(mathfn.sinh)
_HANDLERS[aten.cosh] = _unary(mathfn.cosh)
_HANDLERS[aten.tanh] = _unary(mathfn.tanh)
_HANDLERS[aten.rsqrt] = _unary(mathfn.rsqrt)
_HANDLERS[aten.erf] = _unary(mathfn.erf)
_HANDLERS[aten.erfc] = _unary(mathfn.erfc)


def _pow(func, args, kwargs):
    like = _find_dd(args[:2])
    exponent = args[1]
    # Integer exponents (e.g. the pow(result, 2) in backward formulas) must
    # work for negative bases, which exp(y*log(x)) cannot.
    if isinstance(exponent, (int, float)) and float(exponent).is_integer():
        return _wrap(mathfn.pow_int(_promote(args[0], like), int(exponent)))
    return _wrap(mathfn.pow(_promote(args[0], like), _promote(args[1], like)))


_HANDLERS[aten.pow] = _pow


def _tanh_backward(func, args, kwargs):
    # tanh_backward(grad, out) = grad * (1 - out**2), executed in DD.
    like = _find_dd(args[:2])
    grad = _promote(args[0], like)
    out = _promote(args[1], like)
    one_minus = core.add_d(core.neg(core.mul(out, out)), torch.ones_like(out.hi))
    return _wrap(core.mul(grad, one_minus))


_HANDLERS[aten.tanh_backward] = _tanh_backward


def _where_handler(func, args, kwargs):
    # where(cond, a, b): cond is a plain bool tensor; branches may be
    # DDTensors, plain tensors, or scalars.
    cond = args[0]
    like = _find_dd(args[1:3])
    a = _promote(args[1], like)
    b = _promote(args[2], like)
    return DDTensor(
        torch.where(cond, a.hi, b.hi), torch.where(cond, a.lo, b.lo)
    )


_HANDLERS[aten.where] = _where_handler
_HANDLERS[aten.eq] = _compare(core.eq)
_HANDLERS[aten.ne] = _compare(core.ne)
_HANDLERS[aten.lt] = _compare(core.lt)
_HANDLERS[aten.le] = _compare(core.le)
_HANDLERS[aten.gt] = _compare(core.gt)
_HANDLERS[aten.ge] = _compare(core.ge)
_HANDLERS[aten.sum] = _sum
_HANDLERS[aten.mm] = _mm
_HANDLERS[aten._to_copy] = _to_copy
_HANDLERS[aten.zeros_like] = _zeros_like
_HANDLERS[aten.ones_like] = _ones_like
# empty_like returns zeros for determinism; autograd only uses it as scratch.
_HANDLERS[aten.empty_like] = _zeros_like

for _packet in (
    aten.view,
    aten._unsafe_view,
    aten.slice,
    aten.select,
    aten.transpose,
    aten.t,
    aten.permute,
    aten.expand,
    aten.squeeze,
    aten.unsqueeze,
    aten.cat,
    aten.clone,
    aten.detach,
    aten.alias,
):
    _HANDLERS[_packet] = _passthrough


# ------------------------------------------------------- nn.functional (4b-1)
# Forward implementations; autograd for these ops is a later phase. Scalar
# parameters that torch folds into float64 shortcuts (e.g. 1/alpha) are
# instead applied as full DD divisions so the DD accuracy contract holds.


def _dd(t: DDTensor) -> DD:
    return DD(t._hi, t._lo)


def _sdd(v: float, like) -> DD:
    return _promote(float(v), like)


def _sigmoid_dd(x: DD) -> DD:
    one = torch.ones_like(x.hi)
    return core.div(DD(one, torch.zeros_like(one)), core.add_d(mathfn.exp(core.neg(x)), one))


def _softplus_dd(x: DD, beta: float, threshold: float) -> DD:
    like_hi = x.hi
    xb = core.mul_d(x, torch.full_like(like_hi, float(beta))) if beta != 1 else x
    inner = mathfn.log(core.add_d(mathfn.exp(xb), torch.ones_like(like_hi)))
    if beta != 1:
        inner = core.div(inner, DD(torch.full_like(like_hi, float(beta)), torch.zeros_like(like_hi)))
    passthrough = xb.hi > float(threshold)
    return core._where_dd(passthrough, x, inner)


def _relu_h(func, args, kwargs):
    x = _dd(args[0])
    zero = _sdd(0.0, args[0])
    return _wrap(core._where_dd(core.gt(x, zero), x, zero))


def _hardtanh_h(func, args, kwargs):
    x = _dd(args[0])
    lo = _sdd(args[1] if len(args) > 1 else -1.0, args[0])
    hi = _sdd(args[2] if len(args) > 2 else 1.0, args[0])
    r = core._where_dd(core.lt(x, lo), lo, x)
    return _wrap(core._where_dd(core.gt(r, hi), hi, r))


def _threshold_h(func, args, kwargs):
    x = _dd(args[0])
    return _wrap(
        core._where_dd(core.gt(x, _sdd(args[1], args[0])), x, _sdd(args[2], args[0]))
    )


def _leaky_relu_h(func, args, kwargs):
    x = _dd(args[0])
    slope = float(args[1]) if len(args) > 1 else 0.01
    neg = core.mul_d(x, torch.full_like(x.hi, slope))
    return _wrap(core._where_dd(core.gt(x, _sdd(0.0, args[0])), x, neg))


def _hardshrink_h(func, args, kwargs):
    x = _dd(args[0])
    lambd = _sdd(args[1] if len(args) > 1 else 0.5, args[0])
    keep = core.gt(core.abs(x), lambd)
    return _wrap(core._where_dd(keep, x, _sdd(0.0, args[0])))


def _softshrink_h(func, args, kwargs):
    x = _dd(args[0])
    lam = float(args[1]) if len(args) > 1 else 0.5
    lam_dd = _sdd(lam, args[0])
    neg_lam = _sdd(-lam, args[0])
    upper = core.sub(x, lam_dd)
    lower = core.add(x, lam_dd)
    zero = _sdd(0.0, args[0])
    r = core._where_dd(core.gt(x, lam_dd), upper, zero)
    return _wrap(core._where_dd(core.lt(x, neg_lam), lower, r))


def _sigmoid_h(func, args, kwargs):
    return _wrap(_sigmoid_dd(_dd(args[0])))


def _silu_h(func, args, kwargs):
    x = _dd(args[0])
    return _wrap(core.mul(x, _sigmoid_dd(x)))


def _softplus_h(func, args, kwargs):
    beta = args[1] if len(args) > 1 else 1
    threshold = args[2] if len(args) > 2 else 20
    return _wrap(_softplus_dd(_dd(args[0]), float(beta), float(threshold)))


def _log_sigmoid_forward_h(func, args, kwargs):
    x = _dd(args[0])
    out = core.neg(_softplus_dd(core.neg(x), 1.0, 80.0))
    zero = torch.zeros_like(x.hi)
    return _wrap(out), DDTensor(zero, torch.zeros_like(zero))


def _elu_h(func, args, kwargs):
    x = _dd(args[0])
    alpha = float(args[1]) if len(args) > 1 else 1.0
    scale = float(args[2]) if len(args) > 2 else 1.0
    input_scale = float(args[3]) if len(args) > 3 else 1.0
    inner = core.mul_d(x, torch.full_like(x.hi, input_scale)) if input_scale != 1 else x
    neg = core.mul_d(
        core.add_d(mathfn.exp(inner), -torch.ones_like(x.hi)),
        torch.full_like(x.hi, alpha),
    )
    sel = core._where_dd(core.gt(x, _sdd(0.0, args[0])), x, neg)
    if scale != 1:
        sel = core.mul_d(sel, torch.full_like(x.hi, scale))
    return _wrap(sel)


def _celu_h(func, args, kwargs):
    # x/alpha is a full DD division (torch's f64 1/alpha shortcut would
    # cost ~2**-52 relative error in the exponent argument).
    x = _dd(args[0])
    alpha = float(args[1]) if len(args) > 1 else 1.0
    alpha_dd = _sdd(alpha, args[0])
    neg = core.mul_d(
        core.add_d(mathfn.exp(core.div(x, alpha_dd)), -torch.ones_like(x.hi)),
        torch.full_like(x.hi, alpha),
    )
    return _wrap(core._where_dd(core.gt(x, _sdd(0.0, args[0])), x, neg))


def _hardsigmoid_dd(x: DD, like) -> DD:
    six = _sdd(6.0, like)
    shifted = core.div(core.add_d(x, 3.0 * torch.ones_like(x.hi)), six)
    zero = _sdd(0.0, like)
    one = _sdd(1.0, like)
    r = core._where_dd(core.lt(shifted, zero), zero, shifted)
    return core._where_dd(core.gt(r, one), one, r)


def _hardsigmoid_h(func, args, kwargs):
    return _wrap(_hardsigmoid_dd(_dd(args[0]), args[0]))


def _hardswish_h(func, args, kwargs):
    x = _dd(args[0])
    return _wrap(core.mul(x, _hardsigmoid_dd(x, args[0])))


def _mish_h(func, args, kwargs):
    x = _dd(args[0])
    return _wrap(core.mul(x, mathfn.tanh(_softplus_dd(x, 1.0, 80.0))))


_GELU_C = 0.7978845608028654  # sqrt(2/pi) as computed by aten in float64


def _gelu_h(func, args, kwargs):
    approximate = kwargs.get("approximate", "none")
    x = _dd(args[0])
    if approximate != "tanh":
        # Exact variant: 0.5 * x * (1 + erf(x / sqrt(2))).
        from . import dd_const

        inv_sqrt2 = DD(
            torch.full_like(x.hi, dd_const.INV_SQRT2[0]),
            torch.full_like(x.hi, dd_const.INV_SQRT2[1]),
        )
        e = mathfn.erf(core.mul(x, inv_sqrt2))
        half_x = DD(x.hi * 0.5, x.lo * 0.5)
        return _wrap(core.mul(half_x, core.add_d(e, torch.ones_like(x.hi))))
    inner = core.mul_d(
        core.add(x, core.mul_d(mathfn.pow_int(x, 3), torch.full_like(x.hi, 0.044715))),
        torch.full_like(x.hi, _GELU_C),
    )
    half_x = DD(x.hi * 0.5, x.lo * 0.5)
    return _wrap(core.mul(half_x, core.add_d(mathfn.tanh(inner), torch.ones_like(x.hi))))


def _glu_h(func, args, kwargs):
    x = args[0]
    d = (args[1] if len(args) > 1 else -1) % x._hi.dim()
    h = x._hi.size(d) // 2
    first = DD(x._hi.narrow(d, 0, h).contiguous(), x._lo.narrow(d, 0, h).contiguous())
    second = DD(x._hi.narrow(d, h, h).contiguous(), x._lo.narrow(d, h, h).contiguous())
    return _wrap(core.mul(first, _sigmoid_dd(second)))


def _prelu_h(func, args, kwargs):
    x = _dd(args[0])
    w = _promote(args[1], args[0])
    if w.hi.numel() != 1:
        shape = [1] * x.hi.dim()
        shape[1] = w.hi.numel()
        w = DD(w.hi.reshape(shape), w.lo.reshape(shape))
    return _wrap(
        core._where_dd(core.gt(x, _sdd(0.0, args[0])), x, core.mul(w, x))
    )


def _reduce_dims(pair: DD, dims, keepdim, reducer):
    norm = sorted({d % pair.hi.dim() for d in dims}, reverse=True)
    for d in norm:
        pair = reducer(pair, d)
    if not keepdim:
        for d in norm:
            pair = DD(pair.hi.squeeze(d), pair.lo.squeeze(d))
    return pair


def _extreme_h(largest):
    def handler(func, args, kwargs):
        x = args[0]
        dims = args[1] if len(args) > 1 else []
        keepdim = args[2] if len(args) > 2 else kwargs.get("keepdim", False)
        fn = core.amax if largest else core.amin
        pair = _dd(x)
        if not dims:
            return _wrap(fn(pair))
        return _wrap(
            _reduce_dims(pair, dims, keepdim, lambda p, d: fn(p, dim=d, keepdim=True))
        )

    return handler


def _mean_h(func, args, kwargs):
    x = args[0]
    dtype = kwargs.get("dtype")
    if dtype not in (None, torch.float64):
        return func(x._hi.to(dtype), *args[1:],
                    **{k: v for k, v in kwargs.items() if k != "dtype"})
    pair = _dd(x)
    dims = args[1] if len(args) > 1 else None
    if dims is None:
        return _wrap(core.mean(pair))
    keepdim = args[2] if len(args) > 2 else kwargs.get("keepdim", False)
    count = 1
    for d in dims:
        count *= x._hi.size(d)
    total = _reduce_dims(pair, dims, keepdim, lambda p, d: core.sum(p, dim=d, keepdim=True))
    denom = DD(
        torch.full((), float(count), dtype=torch.float64, device=x._hi.device),
        torch.zeros((), dtype=torch.float64, device=x._hi.device),
    )
    return _wrap(core.div(total, denom))


def _softmax_h(func, args, kwargs):
    return _wrap(mathfn.softmax(_dd(args[0]), args[1]))


def _log_softmax_h(func, args, kwargs):
    return _wrap(mathfn.log_softmax(_dd(args[0]), args[1]))


def _addmm_h(func, args, kwargs):
    like = _find_dd(args[:3])
    bias = _promote(args[0], like)
    m1 = _promote(args[1], like)
    m2 = _promote(args[2], like)
    beta = float(kwargs.get("beta", 1))
    alpha = float(kwargs.get("alpha", 1))
    prod = core.mm(m1, m2)
    if alpha != 1:
        prod = core.mul_d(prod, torch.full_like(prod.hi, alpha))
    if beta != 1:
        bias = core.mul_d(bias, torch.full_like(bias.hi, beta))
    return _wrap(core.add(prod, bias))


def _bmm_h(func, args, kwargs):
    like = _find_dd(args[:2])
    a = _promote(args[0], like)
    b = _promote(args[1], like)
    outs = [
        core.mm(DD(a.hi[i], a.lo[i]), DD(b.hi[i], b.lo[i]))
        for i in range(a.hi.size(0))
    ]
    return DDTensor(
        torch.stack([o.hi for o in outs]), torch.stack([o.lo for o in outs])
    )


def _mse_loss_h(func, args, kwargs):
    like = _find_dd(args[:2])
    d = core.sub(_promote(args[0], like), _promote(args[1], like))
    sq = core.mul(d, d)
    reduction = args[2] if len(args) > 2 else 1
    if reduction == 0:
        return _wrap(sq)
    if reduction == 2:
        return _wrap(core.sum(sq))
    return _wrap(core.mean(DD(sq.hi.reshape(-1), sq.lo.reshape(-1))))


def _mean_over_trailing(pair: DD, kdims: int):
    dims = list(range(pair.hi.dim() - kdims, pair.hi.dim()))
    count = 1
    for d in dims:
        count *= pair.hi.size(d)
    total = _reduce_dims(pair, dims, True, lambda p, d: core.sum(p, dim=d, keepdim=True))
    denom = DD(
        torch.full((), float(count), dtype=torch.float64, device=pair.hi.device),
        torch.zeros((), dtype=torch.float64, device=pair.hi.device),
    )
    return core.div(total, denom)


def _native_layer_norm_h(func, args, kwargs):
    x, nshape, w, b, eps = args
    kdims = len(nshape)
    xd = _dd(x)
    mu = _mean_over_trailing(xd, kdims)
    xc = core.sub(xd, mu)
    var = _mean_over_trailing(core.mul(xc, xc), kdims)
    rstd = mathfn.rsqrt(core.add_d(var, torch.full_like(var.hi, float(eps))))
    out = core.mul(xc, rstd)
    if w is not None:
        out = core.mul(out, _promote(w, x))
    if b is not None:
        out = core.add(out, _promote(b, x))
    return _wrap(out), _wrap(mu), _wrap(rstd)


def _fused_rms_norm_h(func, args, kwargs):
    x, nshape, w, eps = args
    if eps is None:
        eps = torch.finfo(torch.float64).eps
    xd = _dd(x)
    ms = _mean_over_trailing(core.mul(xd, xd), len(nshape))
    rrms = mathfn.rsqrt(core.add_d(ms, torch.full_like(ms.hi, float(eps))))
    out = core.mul(xd, rrms)
    if w is not None:
        out = core.mul(out, _promote(w, x))
    return _wrap(out), _wrap(rrms)


def _native_dropout_h(func, args, kwargs):
    x, p, train = args
    hi = args[0]._hi
    if not train or p == 0:
        mask = torch.ones_like(hi, dtype=torch.bool)
        return DDTensor(hi.clone(), args[0]._lo.clone()), mask
    mask = torch.rand_like(hi) >= p
    scale = 1.0 / (1.0 - p)
    scaled = core.mul_d(_dd(args[0]), torch.full_like(hi, scale))
    zero = _sdd(0.0, args[0])
    return _wrap(core._where_dd(mask, scaled, zero)), mask


_HANDLERS[aten.relu] = _relu_h
_HANDLERS[aten.hardtanh] = _hardtanh_h
_HANDLERS[aten.threshold] = _threshold_h
_HANDLERS[aten.leaky_relu] = _leaky_relu_h
_HANDLERS[aten.hardshrink] = _hardshrink_h
_HANDLERS[aten.softshrink] = _softshrink_h
_HANDLERS[aten.sigmoid] = _sigmoid_h
_HANDLERS[aten.silu] = _silu_h
_HANDLERS[aten.softplus] = _softplus_h
_HANDLERS[aten.log_sigmoid_forward] = _log_sigmoid_forward_h
_HANDLERS[aten.elu] = _elu_h
_HANDLERS[aten.celu] = _celu_h
_HANDLERS[aten.hardsigmoid] = _hardsigmoid_h
_HANDLERS[aten.hardswish] = _hardswish_h
_HANDLERS[aten.mish] = _mish_h
_HANDLERS[aten.gelu] = _gelu_h
_HANDLERS[aten.glu] = _glu_h
_HANDLERS[aten._prelu_kernel] = _prelu_h
_HANDLERS[aten.amax] = _extreme_h(True)
_HANDLERS[aten.amin] = _extreme_h(False)
_HANDLERS[aten.mean] = _mean_h
_HANDLERS[aten._softmax] = _softmax_h
_HANDLERS[aten._log_softmax] = _log_softmax_h
_HANDLERS[aten.addmm] = _addmm_h
_HANDLERS[aten.bmm] = _bmm_h
_HANDLERS[aten.mse_loss] = _mse_loss_h
_HANDLERS[aten.native_layer_norm] = _native_layer_norm_h
_HANDLERS[aten._fused_rms_norm] = _fused_rms_norm_h
_HANDLERS[aten.native_dropout] = _native_dropout_h


def _inplace_binary(core_fn):
    # CPU decompositions of composite ops (rms_norm, dropout, ...) use
    # in-place arithmetic on fresh intermediates; mutate the components.
    def handler(func, args, kwargs):
        if kwargs.get("alpha", 1) != 1:
            raise NotImplementedError("alpha != 1 is not supported")
        target = args[0]
        r = core_fn(_dd(target), _promote(args[1], target))
        target._hi.copy_(r.hi)
        target._lo.copy_(r.lo)
        return target

    return handler


def _bernoulli__h(func, args, kwargs):
    target = args[0]
    p = args[1] if len(args) > 1 else 0.5
    generator = kwargs.get("generator")
    if generator is None:
        target._hi.bernoulli_(p)
    else:
        target._hi.bernoulli_(p, generator=generator)
    target._lo.zero_()
    return target


_HANDLERS[aten.add_] = _inplace_binary(core.add)
_HANDLERS[aten.sub_] = _inplace_binary(core.sub)
_HANDLERS[aten.mul_] = _inplace_binary(core.mul)
_HANDLERS[aten.div_] = _inplace_binary(core.div)
_HANDLERS[aten.bernoulli_] = _bernoulli__h


# ------------------------------------------------- nn.functional (4b-1, #2)


def _clamp_dd(x: DD, mn, mx, like) -> DD:
    r = x
    if mn is not None:
        m = _promote(mn, like)
        r = core._where_dd(core.lt(r, m), m, r)
    if mx is not None:
        m = _promote(mx, like)
        r = core._where_dd(core.gt(r, m), m, r)
    return r


def _clamp_h(func, args, kwargs):
    mn = args[1] if len(args) > 1 else kwargs.get("min")
    mx = args[2] if len(args) > 2 else kwargs.get("max")
    return _wrap(_clamp_dd(_dd(args[0]), mn, mx, args[0]))


def _clamp__h(func, args, kwargs):
    target = args[0]
    mn = args[1] if len(args) > 1 else kwargs.get("min")
    mx = args[2] if len(args) > 2 else kwargs.get("max")
    r = _clamp_dd(_dd(target), mn, mx, target)
    target._hi.copy_(r.hi)
    target._lo.copy_(r.lo)
    return target


def _clamp_min_h(func, args, kwargs):
    return _wrap(_clamp_dd(_dd(args[0]), args[1], None, args[0]))


def _clamp_max_h(func, args, kwargs):
    return _wrap(_clamp_dd(_dd(args[0]), None, args[1], args[0]))


def _vector_norm_dd(x: DD, p: float, dims, keepdim, like) -> DD:
    ax = core.abs(x)
    if dims is None or dims == []:
        dims = list(range(x.hi.dim()))
    if p == 2.0:
        total = _reduce_dims(
            core.mul(ax, ax), dims, keepdim, lambda t, d: core.sum(t, dim=d, keepdim=True)
        )
        return core.sqrt(total)
    if p == 1.0:
        return _reduce_dims(ax, dims, keepdim, lambda t, d: core.sum(t, dim=d, keepdim=True))
    if p == float("inf"):
        return _reduce_dims(ax, dims, keepdim, lambda t, d: core.amax(t, dim=d, keepdim=True))
    if p == float("-inf"):
        return _reduce_dims(ax, dims, keepdim, lambda t, d: core.amin(t, dim=d, keepdim=True))
    # General p: (sum |x|**p)**(1/p) through exp/log.
    powed = mathfn.pow(ax, _promote(p, like))
    total = _reduce_dims(powed, dims, keepdim, lambda t, d: core.sum(t, dim=d, keepdim=True))
    inv_p = core.div(_promote(1.0, like), _promote(p, like))
    return mathfn.pow(total, inv_p)


def _linalg_vector_norm_h(func, args, kwargs):
    x = args[0]
    p = float(args[1]) if len(args) > 1 else 2.0
    dims = args[2] if len(args) > 2 else kwargs.get("dim")
    keepdim = args[3] if len(args) > 3 else kwargs.get("keepdim", False)
    if isinstance(dims, int):
        dims = [dims]
    return _wrap(_vector_norm_dd(_dd(x), p, dims, keepdim, x))


def _norm_dim_h(func, args, kwargs):
    x = args[0]
    p = args[1]
    p = 2.0 if p is None else float(p)
    dims = args[2]
    keepdim = args[3] if len(args) > 3 else False
    if isinstance(dims, int):
        dims = [dims]
    return _wrap(_vector_norm_dd(_dd(x), p, dims, keepdim, x))


def _xlogy_h(func, args, kwargs):
    like = _find_dd(args[:2])
    x = _promote(args[0], like)
    y = _promote(args[1], like)
    prod = core.mul(x, mathfn.log(y))
    zero = _sdd(0.0, like)
    return _wrap(core._where_dd(x.hi == 0, zero, prod))


def _reduce_loss(pair: DD, reduction: int) -> DD:
    if reduction == 0:
        return pair
    flat = DD(pair.hi.reshape(-1), pair.lo.reshape(-1))
    if reduction == 2:
        return core.sum(flat)
    return core.mean(flat)


def _smooth_l1_h(func, args, kwargs):
    like = _find_dd(args[:2])
    reduction = args[2] if len(args) > 2 else 1
    beta = float(args[3]) if len(args) > 3 else kwargs.get("beta", 1.0)
    d = core.sub(_promote(args[0], like), _promote(args[1], like))
    ad = core.abs(d)
    beta_dd = _sdd(beta, like)
    sq = core.div(core.mul(d, d), _sdd(2.0 * beta, like))
    lin = core.add_d(ad, torch.full_like(ad.hi, -0.5 * beta))
    return _wrap(_reduce_loss(core._where_dd(core.lt(ad, beta_dd), sq, lin), reduction))


def _huber_h(func, args, kwargs):
    like = _find_dd(args[:2])
    reduction = args[2] if len(args) > 2 else 1
    delta = float(args[3]) if len(args) > 3 else kwargs.get("delta", 1.0)
    d = core.sub(_promote(args[0], like), _promote(args[1], like))
    ad = core.abs(d)
    delta_dd = _sdd(delta, like)
    sq = core.mul_d(core.mul(d, d), torch.full_like(ad.hi, 0.5))
    lin = core.mul_d(
        core.add_d(ad, torch.full_like(ad.hi, -0.5 * delta)),
        torch.full_like(ad.hi, delta),
    )
    return _wrap(_reduce_loss(core._where_dd(core.le(ad, delta_dd), sq, lin), reduction))


def _bce_h(func, args, kwargs):
    like = _find_dd(args[:2])
    x = _promote(args[0], like)
    t = _promote(args[1], like)
    w = args[2] if len(args) > 2 else None
    reduction = args[3] if len(args) > 3 else 1
    one = torch.ones_like(x.hi)
    loss = core.neg(
        core.add(
            core.mul(t, mathfn.log(x)),
            core.mul(
                core.add_d(core.neg(t), one), mathfn.log(core.add_d(core.neg(x), one))
            ),
        )
    )
    if w is not None:
        loss = core.mul(loss, _promote(w, like))
    return _wrap(_reduce_loss(loss, reduction))


def _bce_logits_h(func, args, kwargs):
    like = _find_dd(args[:2])
    x = _promote(args[0], like)
    t = _promote(args[1], like)
    w = args[2] if len(args) > 2 else None
    pos_w = args[3] if len(args) > 3 else None
    reduction = args[4] if len(args) > 4 else 1
    one = torch.ones_like(x.hi)
    # Stable form: (1 - t) * x + coeff * softplus(-x), with
    # coeff = 1 + (pos_weight - 1) * t.
    sp = _softplus_dd(core.neg(x), 1.0, 80.0)
    if pos_w is not None:
        pw = _promote(pos_w, like)
        coeff = core.add_d(core.mul(core.add_d(pw, -one), t), one)
        sp = core.mul(coeff, sp)
    loss = core.add(core.mul(core.add_d(core.neg(t), one), x), sp)
    if w is not None:
        loss = core.mul(loss, _promote(w, like))
    return _wrap(_reduce_loss(loss, reduction))


def _nll_loss_forward_h(func, args, kwargs):
    x, target, weight, reduction, ignore_index = args
    n = x._hi.size(0)
    ar = torch.arange(n, device=x._hi.device)
    sel = DD(x._hi[ar, target], x._lo[ar, target])
    if weight is not None:
        w = _promote(weight, x)
        w_sel = DD(w.hi[target], w.lo[target])
    else:
        w_sel = DD(torch.ones_like(sel.hi), torch.zeros_like(sel.hi))
    valid = target != ignore_index
    zero = _sdd(0.0, x)
    losses = core._where_dd(valid, core.mul(core.neg(sel), w_sel), zero)
    w_masked = core._where_dd(valid, w_sel, zero)
    total_w = core.sum(w_masked)
    if reduction == 0:
        return _wrap(losses), _wrap(total_w)
    total = core.sum(losses)
    if reduction == 2:
        return _wrap(total), _wrap(total_w)
    return _wrap(core.div(total, total_w)), _wrap(total_w)


def _channel_stats(xd: DD, reduce_dims, count):
    total = _reduce_dims(xd, reduce_dims, True, lambda t, d: core.sum(t, dim=d, keepdim=True))
    denom = DD(
        torch.full((), float(count), dtype=torch.float64, device=xd.hi.device),
        torch.zeros((), dtype=torch.float64, device=xd.hi.device),
    )
    mu = core.div(total, denom)
    xc = core.sub(xd, mu)
    var_total = _reduce_dims(
        core.mul(xc, xc), reduce_dims, True, lambda t, d: core.sum(t, dim=d, keepdim=True)
    )
    var = core.div(var_total, denom)
    return mu, xc, var


def _batch_norm_impl(x, weight, bias, running_mean, running_var, training, momentum, eps):
    xd = _dd(x)
    ndim = x._hi.dim()
    reduce_dims = [0] + list(range(2, ndim))
    cshape = [1] * ndim
    cshape[1] = x._hi.size(1)

    def _channel(v):
        p = _promote(v, x)
        return DD(p.hi.reshape(cshape), p.lo.reshape(cshape))

    if training:
        count = x._hi.numel() // x._hi.size(1)
        mu, xc, var = _channel_stats(xd, reduce_dims, count)
        if running_mean is not None:
            # Best-effort running-stat update (unbiased variance), written
            # back into whatever tensor type the caller handed us.
            unbiased = core.mul_d(
                var, torch.full_like(var.hi, count / max(count - 1, 1))
            )
            for buf, stat in ((running_mean, mu), (running_var, unbiased)):
                flat = stat.hi.reshape(-1)
                if isinstance(buf, DDTensor):
                    buf._hi.mul_(1 - momentum).add_(flat, alpha=momentum)
                    buf._lo.mul_(1 - momentum).add_(
                        stat.lo.reshape(-1), alpha=momentum
                    )
                else:
                    buf.mul_(1 - momentum).add_(flat, alpha=momentum)
    else:
        mu = _channel(running_mean)
        var = _channel(running_var)
        xc = core.sub(xd, mu)
    rstd = mathfn.rsqrt(core.add_d(var, torch.full_like(var.hi, float(eps))))
    out = core.mul(xc, rstd)
    if weight is not None:
        out = core.mul(out, _channel(weight))
    if bias is not None:
        out = core.add(out, _channel(bias))
    return out, mu, rstd


def _native_batch_norm_h(func, args, kwargs):
    x, weight, bias, rm, rv, training, momentum, eps = args
    out, mu, rstd = _batch_norm_impl(x, weight, bias, rm, rv, training, momentum, eps)
    return _wrap(out), _wrap(mu), _wrap(rstd)


def _cudnn_batch_norm_h(func, args, kwargs):
    x, weight, bias, rm, rv, training, momentum, eps = args
    out, mu, rstd = _batch_norm_impl(x, weight, bias, rm, rv, training, momentum, eps)
    reserve = torch.empty(0, dtype=torch.uint8, device=x._hi.device)
    return _wrap(out), _wrap(mu), _wrap(rstd), reserve


def _native_group_norm_h(func, args, kwargs):
    x, weight, bias, n, c, hxw, groups, eps = args
    xd = _dd(x)
    grouped = DD(
        xd.hi.reshape(n, groups, -1), xd.lo.reshape(n, groups, -1)
    )
    count = grouped.hi.size(2)
    mu, xc, var = _channel_stats(grouped, [2], count)
    rstd = mathfn.rsqrt(core.add_d(var, torch.full_like(var.hi, float(eps))))
    out = core.mul(xc, rstd)
    out = DD(out.hi.reshape(x._hi.shape), out.lo.reshape(x._hi.shape))
    cshape = [1] * x._hi.dim()
    cshape[1] = c

    if weight is not None:
        w = _promote(weight, x)
        out = core.mul(out, DD(w.hi.reshape(cshape), w.lo.reshape(cshape)))
    if bias is not None:
        b = _promote(bias, x)
        out = core.add(out, DD(b.hi.reshape(cshape), b.lo.reshape(cshape)))
    return _wrap(out), _wrap(DD(mu.hi.reshape(n, groups), mu.lo.reshape(n, groups))), _wrap(
        DD(rstd.hi.reshape(n, groups), rstd.lo.reshape(n, groups))
    )


_HANDLERS[aten.clamp] = _clamp_h
_HANDLERS[aten.clamp_] = _clamp__h
_HANDLERS[aten.clamp_min] = _clamp_min_h
_HANDLERS[aten.clamp_max] = _clamp_max_h
_HANDLERS[aten.linalg_vector_norm] = _linalg_vector_norm_h
_HANDLERS[aten.norm] = _norm_dim_h
_HANDLERS[aten.xlogy] = _xlogy_h
_HANDLERS[aten.smooth_l1_loss] = _smooth_l1_h
_HANDLERS[aten.huber_loss] = _huber_h
_HANDLERS[aten.binary_cross_entropy] = _bce_h
_HANDLERS[aten.binary_cross_entropy_with_logits] = _bce_logits_h
_HANDLERS[aten.nll_loss_forward] = _nll_loss_forward_h
_HANDLERS[aten.native_batch_norm] = _native_batch_norm_h
_HANDLERS[aten.cudnn_batch_norm] = _cudnn_batch_norm_h
_HANDLERS[aten.native_group_norm] = _native_group_norm_h


def _clamp_min__h(func, args, kwargs):
    target = args[0]
    r = _clamp_dd(_dd(target), args[1], None, target)
    target._hi.copy_(r.hi)
    target._lo.copy_(r.lo)
    return target


_HANDLERS[aten.clamp_min_] = _clamp_min__h


# ------------------------------------------------- nn.functional (4b-1, #3)


def _soft_margin_h(func, args, kwargs):
    like = _find_dd(args[:2])
    x = _promote(args[0], like)
    t = _promote(args[1], like)
    reduction = args[2] if len(args) > 2 else 1
    loss = _softplus_dd(core.neg(core.mul(t, x)), 1.0, 80.0)
    return _wrap(_reduce_loss(loss, reduction))


def _multi_margin_h(func, args, kwargs):
    x, target = args[0], args[1]
    p = int(args[2]) if len(args) > 2 else 1
    margin = float(args[3]) if len(args) > 3 else 1.0
    weight = args[4] if len(args) > 4 else None
    reduction = args[5] if len(args) > 5 else 1
    xd = _dd(x)
    n, c = x._hi.shape
    ar = torch.arange(n, device=x._hi.device)
    xt = DD(x._hi[ar, target].unsqueeze(1), x._lo[ar, target].unsqueeze(1))
    diff = core.add_d(core.sub(xd, xt), torch.full_like(x._hi, margin))
    zero = _sdd(0.0, x)
    hinge = core._where_dd(core.gt(diff, zero), diff, zero)
    if p == 2:
        hinge = core.mul(hinge, hinge)
    if weight is not None:
        w = _promote(weight, x)
        wt = DD(w.hi[target].unsqueeze(1), w.lo[target].unsqueeze(1))
        hinge = core.mul(hinge, wt)
    # Zero out the target class itself.
    mask = torch.ones_like(x._hi, dtype=torch.bool)
    mask[ar, target] = False
    hinge = core._where_dd(mask, hinge, zero)
    per_sample = core.sum(hinge, dim=1)
    denom = DD(
        torch.full((), float(c), dtype=torch.float64, device=x._hi.device),
        torch.zeros((), dtype=torch.float64, device=x._hi.device),
    )
    return _wrap(_reduce_loss(core.div(per_sample, denom), reduction))


def _multilabel_margin_h(func, args, kwargs):
    x, target = args[0], args[1]
    reduction = args[2] if len(args) > 2 else 1
    xd = _dd(x)
    n, c = x._hi.shape
    is_target = torch.zeros(n, c, dtype=torch.bool, device=x._hi.device)
    for i in range(n):
        for t in target[i].tolist():
            if t < 0:
                break
            is_target[i, t] = True
    # hinge(1 - (x_t - x_j)) summed over target t and non-target j.
    diff = core.add_d(
        core.sub(
            DD(x._hi.unsqueeze(2), x._lo.unsqueeze(2)),
            DD(x._hi.unsqueeze(1), x._lo.unsqueeze(1)),
        ),
        torch.ones(n, 1, 1, dtype=torch.float64, device=x._hi.device),
    )  # element [n, j, t] = 1 + x_j - x_t (j on dim 1, t on dim 2)
    zero = _sdd(0.0, x)
    hinge = core._where_dd(core.gt(diff, zero), diff, zero)
    pair_mask = (~is_target).unsqueeze(2) & is_target.unsqueeze(1)
    hinge = core._where_dd(pair_mask, hinge, zero)
    per_sample = core.sum(core.sum(hinge, dim=2), dim=1)
    denom = DD(
        torch.full((), float(c), dtype=torch.float64, device=x._hi.device),
        torch.zeros((), dtype=torch.float64, device=x._hi.device),
    )
    out = _reduce_loss(core.div(per_sample, denom), reduction)
    if "forward" in str(func):
        # Schema: (Tensor output, Tensor is_target).
        return _wrap(out), is_target.to(target.dtype)
    return _wrap(out)


def _pdist_h(func, args, kwargs):
    x = args[0]
    p = float(args[1]) if len(args) > 1 else 2.0
    n = x._hi.size(0)
    iu = torch.triu_indices(n, n, 1, device=x._hi.device)
    a = DD(x._hi[iu[0]], x._lo[iu[0]])
    b = DD(x._hi[iu[1]], x._lo[iu[1]])
    return _wrap(_vector_norm_dd(core.sub(a, b), p, [1], False, x))


def _constant_pad_nd_h(func, args, kwargs):
    x, pad = args[0], args[1]
    value = float(args[2]) if len(args) > 2 else 0.0
    hi = torch.ops.aten.constant_pad_nd(x._hi, pad, value)
    lo = torch.ops.aten.constant_pad_nd(x._lo, pad, 0.0)
    return DDTensor(hi, lo)


def _col2im_h(func, args, kwargs):
    # fold: overlapping patches must accumulate in DD, not float64, so add
    # them position by position (kernel offsets never overlap themselves).
    x, output_size, kernel_size, dilation, padding, stride = args
    n = x._hi.size(0)
    kh, kw = kernel_size
    dh, dw = dilation
    ph, pw = padding
    sh, sw = stride
    oh, ow = output_size
    c = x._hi.size(1) // (kh * kw)
    height = oh + 2 * ph
    width = ow + 2 * pw
    lh = (height - (kh - 1) * dh - 1) // sh + 1
    lw = (width - (kw - 1) * dw - 1) // sw + 1
    cols_hi = x._hi.reshape(n, c, kh, kw, lh, lw)
    cols_lo = x._lo.reshape(n, c, kh, kw, lh, lw)
    acc_hi = torch.zeros(n, c, height, width, dtype=torch.float64, device=x._hi.device)
    acc_lo = torch.zeros_like(acc_hi)
    for i in range(kh):
        for j in range(kw):
            hs = slice(i * dh, i * dh + (lh - 1) * sh + 1, sh)
            ws = slice(j * dw, j * dw + (lw - 1) * sw + 1, sw)
            view = DD(acc_hi[:, :, hs, ws], acc_lo[:, :, hs, ws])
            patch = DD(cols_hi[:, :, i, j], cols_lo[:, :, i, j])
            s = core.add(view, patch)
            acc_hi[:, :, hs, ws] = s.hi
            acc_lo[:, :, hs, ws] = s.lo
    out_hi = acc_hi[:, :, ph : ph + oh, pw : pw + ow].contiguous()
    out_lo = acc_lo[:, :, ph : ph + oh, pw : pw + ow].contiguous()
    return DDTensor(out_hi, out_lo)


def _affine_grid_h(func, args, kwargs):
    theta, size, align_corners = args
    eye = torch.zeros(1, 2, 3, dtype=torch.float64, device=theta._hi.device)
    eye[0, 0, 0] = 1.0
    eye[0, 1, 1] = 1.0
    base = torch.ops.aten.affine_grid_generator(eye, [1] + list(size[1:]), align_corners)
    h, w = base.shape[1:3]
    ones = torch.ones(h * w, 1, dtype=torch.float64, device=theta._hi.device)
    base3 = torch.cat([base.reshape(h * w, 2), ones], dim=1)  # (HW, 3)
    n = theta._hi.size(0)
    td = _dd(theta)
    outs = [
        core.mm(
            DD(base3, torch.zeros_like(base3)),
            DD(td.hi[i].transpose(0, 1).contiguous(), td.lo[i].transpose(0, 1).contiguous()),
        )
        for i in range(n)
    ]
    hi = torch.stack([o.hi for o in outs]).reshape(n, h, w, 2)
    lo = torch.stack([o.lo for o in outs]).reshape(n, h, w, 2)
    return DDTensor(hi, lo)


def _rrelu_with_noise_h(func, args, kwargs):
    x = args[0]
    noise = args[1]
    lower = float(args[2]) if len(args) > 2 else 1.0 / 8
    upper = float(args[3]) if len(args) > 3 else 1.0 / 3
    training = bool(args[4]) if len(args) > 4 else False
    xd = _dd(x)
    if training:
        slopes = torch.empty_like(x._hi).uniform_(lower, upper)
    else:
        slopes = torch.full_like(x._hi, (lower + upper) / 2)
    if isinstance(noise, DDTensor):
        noise._hi.copy_(torch.where(x._hi < 0, slopes, torch.ones_like(slopes)))
        noise._lo.zero_()
    zero = _sdd(0.0, x)
    neg = core.mul_d(xd, slopes)
    return _wrap(core._where_dd(core.lt(xd, zero), neg, xd))


def _exponential__h(func, args, kwargs):
    target = args[0]
    lambd = float(args[1]) if len(args) > 1 else 1.0
    generator = kwargs.get("generator")
    if generator is None:
        target._hi.exponential_(lambd)
    else:
        target._hi.exponential_(lambd, generator=generator)
    target._lo.zero_()
    return target


def _fill__h(func, args, kwargs):
    target = args[0]
    target._hi.fill_(float(args[1]))
    target._lo.zero_()
    return target


def _sqrt__h(func, args, kwargs):
    target = args[0]
    r = core.sqrt(_dd(target))
    target._hi.copy_(r.hi)
    target._lo.copy_(r.lo)
    return target


def _new_empty_h(func, args, kwargs):
    x = args[0]
    size = args[1]
    dtype = kwargs.get("dtype")
    if dtype not in (None, torch.float64):
        return torch.zeros(
            size, dtype=dtype, device=kwargs.get("device", x._hi.device)
        )
    hi = torch.zeros(size, dtype=torch.float64, device=x._hi.device)
    return DDTensor(hi, torch.zeros_like(hi))


_HANDLERS[aten.soft_margin_loss] = _soft_margin_h
_HANDLERS[aten.multi_margin_loss] = _multi_margin_h
_HANDLERS[aten.multilabel_margin_loss] = _multilabel_margin_h
_HANDLERS[aten.multilabel_margin_loss_forward] = _multilabel_margin_h
_HANDLERS[aten._pdist_forward] = _pdist_h
_HANDLERS[aten.constant_pad_nd] = _constant_pad_nd_h
_HANDLERS[aten.col2im] = _col2im_h
_HANDLERS[aten.affine_grid_generator] = _affine_grid_h
_HANDLERS[aten.rrelu_with_noise] = _rrelu_with_noise_h
_HANDLERS[aten.exponential_] = _exponential__h
_HANDLERS[aten.fill_] = _fill__h
_HANDLERS[aten.sqrt_] = _sqrt__h
_HANDLERS[aten.new_empty] = _new_empty_h

for _packet in (
    aten.channel_shuffle,
    aten.native_channel_shuffle,
    aten.im2col,
    aten.pixel_shuffle,
    aten.pixel_unshuffle,
    aten.reflection_pad1d,
    aten.reflection_pad2d,
    aten.reflection_pad3d,
    aten.replication_pad1d,
    aten.replication_pad2d,
    aten.replication_pad3d,
    aten.max_unpool2d,
    aten.max_unpool3d,
    aten.embedding,
):
    _HANDLERS[_packet] = _passthrough


def _trilinear_h(func, args, kwargs):
    i1, i2, i3, e1, e2, e3, sumdim = args[:7]
    like = _find_dd(args[:3])

    def prep(v, dims):
        p = _promote(v, like)
        hi, lo = p.hi, p.lo
        for d in sorted(dims):
            hi = hi.unsqueeze(d)
            lo = lo.unsqueeze(d)
        return DD(hi, lo)

    prod = core.mul(core.mul(prep(i1, e1), prep(i2, e2)), prep(i3, e3))
    return _wrap(
        _reduce_dims(
            prod, list(sumdim), False, lambda t, d: core.sum(t, dim=d, keepdim=True)
        )
    )


def _extreme_dim_h(largest):
    def handler(func, args, kwargs):
        x, dim = args[0], args[1]
        keepdim = args[2] if len(args) > 2 else kwargs.get("keepdim", False)
        pair = _dd(x)
        fn = core.amax if largest else core.amin
        vals = fn(pair, dim=dim, keepdim=True)
        mask = core.eq(pair, vals)
        idx = torch.argmax(mask.to(torch.int8), dim=dim, keepdim=keepdim)
        if not keepdim:
            vals = DD(vals.hi.squeeze(dim), vals.lo.squeeze(dim))
        return _wrap(vals), idx

    return handler


def _scatter__h(func, args, kwargs):
    target, dim, index = args[0], args[1], args[2]
    src = args[3]
    if isinstance(src, DDTensor):
        target._hi.scatter_(dim, index, src._hi)
        target._lo.scatter_(dim, index, src._lo)
    else:
        target._hi.scatter_(dim, index, float(src))
        target._lo.scatter_(dim, index, 0.0)
    return target


_HANDLERS[aten._trilinear] = _trilinear_h
_HANDLERS[aten.max] = _extreme_dim_h(True)
_HANDLERS[aten.min] = _extreme_dim_h(False)
_HANDLERS[aten.scatter_] = _scatter__h


# ------------------------------------------------- nn.functional (4b-2)

import itertools as _itertools


def _pad_dd(x: DD, spatial_pad, value_hi=0.0) -> DD:
    """Pad spatial dims; entries are ints (symmetric) or (left, right)."""
    pad = []
    for p in reversed(spatial_pad):
        if isinstance(p, tuple):
            pad.extend([p[0], p[1]])
        else:
            pad.extend([p, p])
    if all(p == 0 for p in pad):
        return x
    hi = torch.ops.aten.constant_pad_nd(x.hi, pad, value_hi)
    lo = torch.ops.aten.constant_pad_nd(x.lo, pad, 0.0)
    return DD(hi, lo)


def _pool_out_size(in_sz, k_eff, s, p, ceil_mode):
    if ceil_mode:
        out = -(-(in_sz + 2 * p - k_eff) // s) + 1
        # The last window must start inside the input or left padding.
        if (out - 1) * s >= in_sz + p:
            out -= 1
        return out
    return (in_sz + 2 * p - k_eff) // s + 1


def _kernel_slice(offsets, dilation, stride, out_sizes):
    return tuple(
        slice(o * d, o * d + (n - 1) * s + 1, s)
        for o, d, s, n in zip(offsets, dilation, stride, out_sizes)
    )


def _convolution_h(func, args, kwargs):
    x, w, bias = args[0], args[1], args[2]
    stride, padding, dilation = list(args[3]), list(args[4]), list(args[5])
    transposed, output_padding, groups = args[6], list(args[7]), args[8]
    xd = _promote(x, x if isinstance(x, DDTensor) else w)
    like = x if isinstance(x, DDTensor) else w
    wd = _promote(w, like)
    nd = xd.hi.dim() - 2
    n = xd.hi.size(0)
    kernel = list(wd.hi.shape[2:])
    in_spatial = list(xd.hi.shape[2:])

    if not transposed:
        cout = wd.hi.size(0)
        cin_g = wd.hi.size(1)
        cout_g = cout // groups
        out_sizes = [
            (in_spatial[i] + 2 * padding[i] - dilation[i] * (kernel[i] - 1) - 1)
            // stride[i]
            + 1
            for i in range(nd)
        ]
        xp = _pad_dd(xd, padding)
        l_out = 1
        for s in out_sizes:
            l_out *= s
        acc = None
        for offsets in _itertools.product(*[range(k) for k in kernel]):
            slc = (slice(None), slice(None)) + _kernel_slice(
                offsets, dilation, stride, out_sizes
            )
            xs_hi = xp.hi[slc].reshape(n, groups, cin_g, l_out)
            xs_lo = xp.lo[slc].reshape(n, groups, cin_g, l_out)
            w_hi = wd.hi[(slice(None), slice(None)) + offsets]  # (cout, cin_g)
            w_lo = wd.lo[(slice(None), slice(None)) + offsets]
            parts = []
            for g in range(groups):
                a = DD(
                    w_hi[g * cout_g : (g + 1) * cout_g],
                    w_lo[g * cout_g : (g + 1) * cout_g],
                )
                bmat = DD(
                    xs_hi[:, g].transpose(0, 1).reshape(cin_g, n * l_out),
                    xs_lo[:, g].transpose(0, 1).reshape(cin_g, n * l_out),
                )
                parts.append(core.mm(a, bmat))  # (cout_g, n*l_out)
            contrib = DD(
                torch.cat([p.hi for p in parts]), torch.cat([p.lo for p in parts])
            )
            acc = contrib if acc is None else core.add(acc, contrib)
        out = DD(
            acc.hi.reshape(cout, n, *out_sizes).transpose(0, 1).contiguous(),
            acc.lo.reshape(cout, n, *out_sizes).transpose(0, 1).contiguous(),
        )
    else:
        cin = wd.hi.size(0)
        cout_g = wd.hi.size(1)
        cout = cout_g * groups
        cin_g = cin // groups
        out_sizes = [
            (in_spatial[i] - 1) * stride[i]
            - 2 * padding[i]
            + dilation[i] * (kernel[i] - 1)
            + 1
            + output_padding[i]
            for i in range(nd)
        ]
        full = [
            (in_spatial[i] - 1) * stride[i]
            + dilation[i] * (kernel[i] - 1)
            + 1
            + output_padding[i]
            for i in range(nd)
        ]
        l_in = 1
        for s in in_spatial:
            l_in *= s
        acc_hi = torch.zeros(cout, n, *full, dtype=torch.float64, device=xd.hi.device)
        acc_lo = torch.zeros_like(acc_hi)
        for offsets in _itertools.product(*[range(k) for k in kernel]):
            parts = []
            for g in range(groups):
                wm = DD(
                    wd.hi[(slice(g * cin_g, (g + 1) * cin_g), slice(None)) + offsets]
                    .transpose(0, 1)
                    .contiguous(),
                    wd.lo[(slice(g * cin_g, (g + 1) * cin_g), slice(None)) + offsets]
                    .transpose(0, 1)
                    .contiguous(),
                )  # (cout_g, cin_g)
                xg = DD(
                    xd.hi[:, g * cin_g : (g + 1) * cin_g]
                    .transpose(0, 1)
                    .reshape(cin_g, n * l_in),
                    xd.lo[:, g * cin_g : (g + 1) * cin_g]
                    .transpose(0, 1)
                    .reshape(cin_g, n * l_in),
                )
                parts.append(core.mm(wm, xg))  # (cout_g, n*l_in)
            contrib_hi = torch.cat([p.hi for p in parts]).reshape(cout, n, *in_spatial)
            contrib_lo = torch.cat([p.lo for p in parts]).reshape(cout, n, *in_spatial)
            slc = (slice(None), slice(None)) + _kernel_slice(
                offsets, dilation, stride, in_spatial
            )
            view = DD(acc_hi[slc], acc_lo[slc])
            s2 = core.add(view, DD(contrib_hi, contrib_lo))
            acc_hi[slc] = s2.hi
            acc_lo[slc] = s2.lo
        crop = (slice(None), slice(None)) + tuple(
            slice(padding[i], padding[i] + out_sizes[i]) for i in range(nd)
        )
        out = DD(
            acc_hi[crop].transpose(0, 1).contiguous(),
            acc_lo[crop].transpose(0, 1).contiguous(),
        )

    if bias is not None:
        b = _promote(bias, like)
        shape = [1, out.hi.size(1)] + [1] * nd
        out = core.add(out, DD(b.hi.reshape(shape), b.lo.reshape(shape)))
    return _wrap(out)


def _avg_pool_nd(x, kernel, stride, padding, ceil_mode, count_include_pad, divisor):
    xd = _dd(x)
    nd = len(kernel)
    in_spatial = list(xd.hi.shape[2:])
    out_sizes = [
        _pool_out_size(in_spatial[i], kernel[i], stride[i], padding[i], ceil_mode)
        for i in range(nd)
    ]
    # Right-extend the padded region so ceil-mode windows have full extent;
    # the overhang contributes zeros to the sum and never to the divisor.
    extra = [
        max(
            0,
            (out_sizes[i] - 1) * stride[i]
            + kernel[i]
            - (in_spatial[i] + 2 * padding[i]),
        )
        for i in range(nd)
    ]
    pads = [(padding[i], padding[i] + extra[i]) for i in range(nd)]
    xp = _pad_dd(xd, pads)
    acc = None
    ones = [1] * nd
    for offsets in _itertools.product(*[range(k) for k in kernel]):
        slc = (slice(None), slice(None)) + _kernel_slice(offsets, ones, stride, out_sizes)
        cand = DD(xp.hi[slc], xp.lo[slc])
        acc = cand if acc is None else core.add(acc, cand)
    if divisor is not None:
        den = torch.full_like(acc.hi, float(divisor))
    elif count_include_pad and all(e == 0 for e in extra):
        count = 1
        for k in kernel:
            count *= k
        den = torch.full_like(acc.hi, float(count))
    else:
        # Exact integer divisor map: count cells inside [-p, in+p) when
        # padding is included, else inside [0, in).
        if count_include_pad:
            region = [in_spatial[i] + 2 * padding[i] for i in range(nd)]
            ind = torch.ones(1, 1, *region, dtype=torch.float64, device=xd.hi.device)
            ind = torch.ops.aten.constant_pad_nd(
                ind, [q for e in reversed(extra) for q in (0, e)], 0.0
            )
        else:
            ind = torch.ones(1, 1, *in_spatial, dtype=torch.float64, device=xd.hi.device)
            ind = torch.ops.aten.constant_pad_nd(
                ind,
                [q for pp in reversed(pads) for q in (pp[0], pp[1])],
                0.0,
            )
        cnt = None
        for offsets in _itertools.product(*[range(k) for k in kernel]):
            slc = (slice(None), slice(None)) + _kernel_slice(
                offsets, ones, stride, out_sizes
            )
            cnt = ind[slc] if cnt is None else cnt + ind[slc]
        den = cnt.expand_as(acc.hi)
    return _wrap(core.div(acc, DD(den, torch.zeros_like(den))))


def _avg_pool2d_h(func, args, kwargs):
    x = args[0]
    kernel = list(args[1])
    stride = list(args[2]) if len(args) > 2 and args[2] else kernel
    padding = list(args[3]) if len(args) > 3 else [0] * len(kernel)
    ceil_mode = args[4] if len(args) > 4 else False
    include = args[5] if len(args) > 5 else True
    divisor = args[6] if len(args) > 6 else None
    if len(padding) == 1:
        padding = padding * len(kernel)
    if len(stride) == 1:
        stride = stride * len(kernel)
    return _avg_pool_nd(x, kernel, stride, padding, ceil_mode, include, divisor)


_avg_pool3d_h = _avg_pool2d_h


def _max_pool_with_indices(x, kernel, stride, padding, dilation, ceil_mode):
    xd = _dd(x)
    nd = len(kernel)
    in_spatial = list(xd.hi.shape[2:])
    k_eff = [dilation[i] * (kernel[i] - 1) + 1 for i in range(nd)]
    out_sizes = [
        _pool_out_size(in_spatial[i], k_eff[i], stride[i], padding[i], ceil_mode)
        for i in range(nd)
    ]
    extra = [
        max(
            0,
            (out_sizes[i] - 1) * stride[i]
            + k_eff[i]
            - (in_spatial[i] + 2 * padding[i]),
        )
        for i in range(nd)
    ]
    pad_list = []
    for i in reversed(range(nd)):
        pad_list.extend([padding[i], padding[i] + extra[i]])
    xp_hi = torch.ops.aten.constant_pad_nd(xd.hi, pad_list, -torch.inf)
    xp_lo = torch.ops.aten.constant_pad_nd(xd.lo, pad_list, 0.0)
    device = xd.hi.device
    coords = [
        torch.arange(o, device=device) * s - p
        for o, s, p in zip(out_sizes, stride, padding)
    ]
    acc = None
    acc_idx = None
    for offsets in _itertools.product(*[range(k) for k in kernel]):
        slc = (slice(None), slice(None)) + _kernel_slice(
            offsets, dilation, stride, out_sizes
        )
        cand = DD(xp_hi[slc], xp_lo[slc])
        flat = None
        for i in range(nd):
            pos = coords[i] + offsets[i] * dilation[i]
            shape = [1] * nd
            shape[i] = -1
            pos = pos.reshape(shape)
            flat = pos if flat is None else flat * in_spatial[i] + pos
        flat = flat.expand(out_sizes).reshape(1, 1, *out_sizes)
        if acc is None:
            acc = cand
            acc_idx = flat.expand_as(cand.hi).clone()
        else:
            take = core.gt(cand, acc)
            acc = core._where_dd(take, cand, acc)
            acc_idx = torch.where(take, flat.expand_as(cand.hi), acc_idx)
    return _wrap(acc), acc_idx


def _max_pool2d_with_indices_h(func, args, kwargs):
    x = args[0]
    kernel = list(args[1])
    stride = list(args[2]) if len(args) > 2 and args[2] else kernel
    padding = list(args[3]) if len(args) > 3 else [0] * len(kernel)
    dilation = list(args[4]) if len(args) > 4 else [1] * len(kernel)
    ceil_mode = args[5] if len(args) > 5 else False
    if len(padding) == 1:
        padding = padding * len(kernel)
    if len(dilation) == 1:
        dilation = dilation * len(kernel)
    return _max_pool_with_indices(x, kernel, stride, padding, dilation, ceil_mode)


_max_pool3d_with_indices_h = _max_pool2d_with_indices_h


def _adaptive_bounds(in_size, out_size):
    return [
        ((o * in_size) // out_size, -(-((o + 1) * in_size) // out_size))
        for o in range(out_size)
    ]


def _adaptive_pool(x, output_size, reduce_max):
    xd = _dd(x)
    nd = len(output_size)
    in_spatial = list(xd.hi.shape[2:])
    output_size = [
        output_size[i] if output_size[i] is not None else in_spatial[i]
        for i in range(nd)
    ]
    bounds = [_adaptive_bounds(in_spatial[i], output_size[i]) for i in range(nd)]
    lead = list(xd.hi.shape[:2])
    out_hi = torch.empty(*lead, *output_size, dtype=torch.float64, device=xd.hi.device)
    out_lo = torch.empty_like(out_hi)
    out_idx = torch.empty(*lead, *output_size, dtype=torch.int64, device=xd.hi.device)
    for cell in _itertools.product(*[range(o) for o in output_size]):
        slc = (slice(None), slice(None)) + tuple(
            slice(bounds[i][cell[i]][0], bounds[i][cell[i]][1]) for i in range(nd)
        )
        slab = DD(
            xd.hi[slc].reshape(*lead, -1).contiguous(),
            xd.lo[slc].reshape(*lead, -1).contiguous(),
        )
        pos = (slice(None), slice(None)) + cell
        if reduce_max:
            vals = core.amax(slab, dim=2)
            mask = core.eq(slab, DD(vals.hi.unsqueeze(2), vals.lo.unsqueeze(2)))
            local = torch.argmax(mask.to(torch.int8), dim=2)
            # Convert the in-slab offset back to a flat input-plane index.
            sizes = [bounds[i][cell[i]][1] - bounds[i][cell[i]][0] for i in range(nd)]
            flat = torch.zeros_like(local)
            rem = local
            for i in range(nd):
                tail = 1
                for s in sizes[i + 1 :]:
                    tail *= s
                coord = rem // tail + bounds[i][cell[i]][0]
                rem = rem % tail
                flat = flat * in_spatial[i] + coord
            out_idx[pos] = flat
        else:
            vals = core.mean(slab, dim=2)
        out_hi[pos] = vals.hi
        out_lo[pos] = vals.lo
    if reduce_max:
        return DDTensor(out_hi, out_lo), out_idx
    return DDTensor(out_hi, out_lo)


def _adaptive_avg_pool2d_h(func, args, kwargs):
    return _adaptive_pool(args[0], list(args[1]), reduce_max=False)


def _adaptive_max_pool2d_h(func, args, kwargs):
    return _adaptive_pool(args[0], list(args[1]), reduce_max=True)


def _fractional_max_pool_h(func, args, kwargs):
    # Window selection is delegated to the plain kernel on hi (ties on hi
    # are then resolved by its rule rather than DD-lexicographically); the
    # selected lo components are gathered by the returned indices.
    x = args[0]
    vals_hi, idx = func(x._hi, *args[1:], **kwargs)
    lo_flat = x._lo.flatten(2)
    lo_sel = torch.gather(lo_flat, 2, idx.flatten(2)).reshape(vals_hi.shape)
    return DDTensor(vals_hi, lo_sel), idx


_HANDLERS[aten.convolution] = _convolution_h
_HANDLERS[aten.avg_pool2d] = _avg_pool2d_h
_HANDLERS[aten.avg_pool3d] = _avg_pool3d_h
_HANDLERS[aten.max_pool2d_with_indices] = _max_pool2d_with_indices_h
_HANDLERS[aten.max_pool3d_with_indices] = _max_pool3d_with_indices_h
_HANDLERS[aten._adaptive_avg_pool2d] = _adaptive_avg_pool2d_h
_HANDLERS[aten._adaptive_avg_pool3d] = _adaptive_avg_pool2d_h
_HANDLERS[aten.adaptive_max_pool2d] = _adaptive_max_pool2d_h
_HANDLERS[aten.adaptive_max_pool3d] = _adaptive_max_pool2d_h
_HANDLERS[aten.fractional_max_pool2d] = _fractional_max_pool_h
_HANDLERS[aten.fractional_max_pool3d] = _fractional_max_pool_h


def _conv_tbc_h(func, args, kwargs):
    # conv_tbc input is (T, B, Cin), weight (k, Cin, Cout): route through
    # the generic convolution after permuting to NCL layout.
    x, w, bias = args[0], args[1], args[2]
    pad = args[3] if len(args) > 3 else 0
    like = x if isinstance(x, DDTensor) else w
    xd = _promote(x, like)
    wd = _promote(w, like)
    x_ncl = DDTensor(
        xd.hi.permute(1, 2, 0).contiguous(), xd.lo.permute(1, 2, 0).contiguous()
    )
    w_oik = DDTensor(
        wd.hi.permute(2, 1, 0).contiguous(), wd.lo.permute(2, 1, 0).contiguous()
    )
    out = _convolution_h(
        None, (x_ncl, w_oik, bias, [1], [pad], [1], False, [0], 1), {}
    )
    return DDTensor(
        out._hi.permute(2, 0, 1).contiguous(), out._lo.permute(2, 0, 1).contiguous()
    )


_HANDLERS[aten.conv_tbc] = _conv_tbc_h


# ------------------------------------------- alpha / rounding completeness


def _floor_dd(q: DD) -> DD:
    f = torch.floor(q.hi)
    # Only an integral hi can be flipped by lo (|lo| <= ulp(hi)/2 is always
    # smaller than the distance of a non-integral hi to the boundary).
    f = torch.where((q.hi == f) & (q.lo < 0), f - 1, f)
    return DD(f, torch.zeros_like(f))


def _ceil_dd(q: DD) -> DD:
    c = torch.ceil(q.hi)
    c = torch.where((q.hi == c) & (q.lo > 0), c + 1, c)
    return DD(c, torch.zeros_like(c))


def _trunc_dd(q: DD) -> DD:
    positive = (q.hi > 0) | ((q.hi == 0) & (q.lo >= 0))
    return core._where_dd(positive, _floor_dd(q), _ceil_dd(q))


def _round_dd(q: DD) -> DD:
    # Half-even on the true dd value: round(hi) is correct unless the
    # dd-exact remainder passes +-0.5 strictly (exact ties keep the even
    # base that torch.round already chose).
    base = torch.round(q.hi)
    d = core.sub(q, DD(base, torch.zeros_like(base)))
    half = DD(torch.full_like(base, 0.5), torch.zeros_like(base))
    neg_half = DD(torch.full_like(base, -0.5), torch.zeros_like(base))
    out = base + core.gt(d, half).to(base.dtype) - core.lt(d, neg_half).to(base.dtype)
    return DD(out, torch.zeros_like(out))


def _unary_exact(fn):
    def handler(func, args, kwargs):
        return _wrap(fn(_dd(args[0])))

    return handler


def _binary_alpha(core_fn, alpha_operand):
    def handler(func, args, kwargs):
        like = _find_dd(args[:2])
        a = _promote(args[0], like)
        b = _promote(args[1], like)
        alpha = kwargs.get("alpha", 1)
        if alpha != 1:
            scale = torch.full_like(
                (a if alpha_operand == 0 else b).hi, float(alpha)
            )
            if alpha_operand == 0:
                a = core.mul_d(a, scale)
            else:
                b = core.mul_d(b, scale)
        return _wrap(core_fn(a, b))

    return handler


def _div_full_h(func, args, kwargs):
    like = _find_dd(args[:2])
    q = core.div(_promote(args[0], like), _promote(args[1], like))
    mode = kwargs.get("rounding_mode")
    if mode == "floor":
        q = _floor_dd(q)
    elif mode == "trunc":
        q = _trunc_dd(q)
    return _wrap(q)


_HANDLERS[aten.add] = _binary_alpha(core.add, 1)
_HANDLERS[aten.sub] = _binary_alpha(core.sub, 1)
_HANDLERS[aten.rsub] = _binary_alpha(lambda x, y: core.sub(y, x), 0)
_HANDLERS[aten.div] = _div_full_h
_HANDLERS[aten.floor_divide] = lambda f, a, k: _div_full_h(f, a, {"rounding_mode": "floor"})
_HANDLERS[aten.floor] = _unary_exact(_floor_dd)
_HANDLERS[aten.ceil] = _unary_exact(_ceil_dd)
_HANDLERS[aten.trunc] = _unary_exact(_trunc_dd)
_HANDLERS[aten.round] = _unary_exact(_round_dd)


# ------------------------------------------------- nn.functional (4b-3)


def _split_h(func, args, kwargs):
    x = args[0]
    size = args[1]
    d = args[2] if len(args) > 2 else kwargs.get("dim", 0)
    his = torch.split(x._hi, size, d)
    los = torch.split(x._lo, size, d)
    return [DDTensor(h, l) for h, l in zip(his, los)]


def _matmul_dd(a: DD, b: DD) -> DD:
    """Batched matmul over leading dims via per-batch core.mm."""
    if a.hi.dim() == 2:
        return core.mm(a, b)
    lead = a.hi.shape[:-2]
    m, k = a.hi.shape[-2:]
    n = b.hi.shape[-1]
    af = DD(a.hi.reshape(-1, m, k), a.lo.reshape(-1, m, k))
    bf = DD(b.hi.reshape(-1, k, n), b.lo.reshape(-1, k, n))
    outs = [
        core.mm(DD(af.hi[i], af.lo[i]), DD(bf.hi[i], bf.lo[i]))
        for i in range(af.hi.size(0))
    ]
    hi = torch.stack([o.hi for o in outs]).reshape(*lead, m, n)
    lo = torch.stack([o.lo for o in outs]).reshape(*lead, m, n)
    return DD(hi, lo)


def _logsumexp_lastdim(x: DD) -> DD:
    m = core.amax(x, dim=x.hi.dim() - 1, keepdim=True)
    shifted = mathfn._shift_neg_inf_safe(x, m)
    total = core.sum(mathfn.exp(shifted), dim=x.hi.dim() - 1, keepdim=True)
    lse = core.add(m, mathfn.log(total))
    return DD(lse.hi.squeeze(-1), lse.lo.squeeze(-1))


def _safe_softmax_dd(x: DD, dim: int) -> DD:
    """softmax that zeros any row that is entirely -inf (fully masked),
    matching ATen's _safe_softmax / math-backend attention semantics.
    A plain softmax leaves such rows as nan (exp(-inf - -inf) = nan)."""
    sm = mathfn.softmax(x, dim)
    fully_masked = (torch.isinf(x.hi) & (x.hi < 0)).all(dim=dim, keepdim=True)
    zero = DD(torch.zeros_like(sm.hi), torch.zeros_like(sm.lo))
    return core._where_dd(fully_masked.expand_as(sm.hi), zero, sm)


def _sdpa_math(q, k, v, attn_mask, dropout_p, is_causal, scale, like):
    import math as _math

    qd = _promote(q, like)
    kd = _promote(k, like)
    vd = _promote(v, like)
    e = qd.hi.size(-1)
    scale_f = float(scale) if scale is not None else 1.0 / _math.sqrt(e)
    kt = DD(kd.hi.transpose(-1, -2), kd.lo.transpose(-1, -2))
    scores = _matmul_dd(qd, kt)
    scores = core.mul_d(scores, torch.full_like(scores.hi, scale_f))
    neg_inf = DD(
        torch.full_like(scores.hi, -torch.inf), torch.zeros_like(scores.hi)
    )
    if is_causal:
        lq, s = scores.hi.shape[-2:]
        keep = torch.ones(lq, s, dtype=torch.bool, device=scores.hi.device).tril()
        scores = core._where_dd(keep, scores, neg_inf)
    if attn_mask is not None:
        if attn_mask.dtype == torch.bool:
            scores = core._where_dd(attn_mask, scores, neg_inf)
        else:
            scores = core.add(scores, _promote(attn_mask, like))
    dim = scores.hi.dim() - 1
    # torch's math/flash attention zeroes fully-masked rows (safe_softmax);
    # a plain softmax would leave them nan.
    attn = _safe_softmax_dd(scores, dim)
    lse = _logsumexp_lastdim(scores)
    if dropout_p and dropout_p > 0:
        keep = torch.rand_like(attn.hi) >= dropout_p
        scale_d = torch.full_like(attn.hi, 1.0 / (1.0 - dropout_p))
        attn = core._where_dd(
            keep, core.mul_d(attn, scale_d), DD(torch.zeros_like(attn.hi), torch.zeros_like(attn.hi))
        )
    out = _matmul_dd(attn, vd)
    return out, lse, attn


def _sdpa_flash_cpu_h(func, args, kwargs):
    q, k, v = args[0], args[1], args[2]
    dropout_p = args[3] if len(args) > 3 else 0.0
    is_causal = args[4] if len(args) > 4 else False
    attn_mask = kwargs.get("attn_mask")
    scale = kwargs.get("scale")
    like = _find_dd(args[:3])
    out, lse, _ = _sdpa_math(q, k, v, attn_mask, dropout_p, is_causal, scale, like)
    return _wrap(out), _wrap(lse)


def _sdpa_math_h(func, args, kwargs):
    q, k, v = args[0], args[1], args[2]
    attn_mask = args[3] if len(args) > 3 else None
    dropout_p = args[4] if len(args) > 4 else 0.0
    is_causal = args[5] if len(args) > 5 else False
    scale = kwargs.get("scale")
    like = _find_dd(args[:3])
    out, _, attn = _sdpa_math(q, k, v, attn_mask, dropout_p, is_causal, scale, like)
    return _wrap(out), _wrap(attn)


def _sdpa_efficient_h(func, args, kwargs):
    q, k, v, attn_bias = args[0], args[1], args[2], args[3]
    is_causal = args[5] if len(args) > 5 else False
    dropout_p = kwargs.get("dropout_p", args[6] if len(args) > 6 else 0.0)
    scale = kwargs.get("scale")
    like = _find_dd(args[:3])
    out, lse, _ = _sdpa_math(q, k, v, attn_bias, dropout_p, is_causal, scale, like)
    seed = torch.zeros((), dtype=torch.int64, device=out.hi.device)
    return _wrap(out), _wrap(lse), seed, seed.clone()


def _safe_softmax_h(func, args, kwargs):
    x, dim = args[0], args[1]
    return _wrap(_safe_softmax_dd(_dd(x), dim))


def _embedding_bag_h(func, args, kwargs):
    weight, indices, offsets = args[0], args[1], args[2]
    mode = args[4] if len(args) > 4 else 0
    per_sample_weights = args[6] if len(args) > 6 else None
    include_last = args[7] if len(args) > 7 else False
    padding_idx = args[8] if len(args) > 8 else None
    wd = _dd(weight)
    n_idx = indices.numel()
    dim = wd.hi.size(1)
    n_bags = offsets.numel() - (1 if include_last else 0)
    device = wd.hi.device
    out_hi = torch.zeros(n_bags, dim, dtype=torch.float64, device=device)
    out_lo = torch.zeros_like(out_hi)
    offset2bag = torch.zeros(n_idx, dtype=torch.int64, device=device)
    bag_size = torch.zeros(n_bags, dtype=torch.int64, device=device)
    max_indices = torch.zeros(n_bags, dim, dtype=torch.int64, device=device)
    off = offsets.cpu().tolist()
    for b in range(n_bags):
        start = off[b]
        end = off[b + 1] if b + 1 < len(off) else n_idx
        sel = indices[start:end]
        if padding_idx is not None and padding_idx >= 0:
            keep = sel != padding_idx
            sel = sel[keep]
        offset2bag[start:end] = b
        bag_size[b] = sel.numel()
        if sel.numel() == 0:
            continue
        emb = DD(wd.hi[sel], wd.lo[sel])  # (k, dim)
        if per_sample_weights is not None:
            psw = _promote(per_sample_weights, weight)
            w_slice = DD(
                psw.hi[start:end].unsqueeze(1), psw.lo[start:end].unsqueeze(1)
            )
            emb = core.mul(emb, w_slice)
        if mode == 2:
            vals = core.amax(emb, dim=0)
            mask = core.eq(emb, DD(vals.hi.unsqueeze(0), vals.lo.unsqueeze(0)))
            local = torch.argmax(mask.to(torch.int8), dim=0)
            max_indices[b] = sel[local]
            out_hi[b], out_lo[b] = vals.hi, vals.lo
        else:
            total = core.sum(emb, dim=0)
            if mode == 1:
                total = core.mean(emb, dim=0)
            out_hi[b], out_lo[b] = total.hi, total.lo
    return (
        DDTensor(out_hi, out_lo),
        offset2bag,
        bag_size,
        max_indices,
    )


def _use_cudnn_ctc_h(func, args, kwargs):
    return False


def _ctc_loss_h(func, args, kwargs):
    logp, targets, input_lengths, target_lengths = args[0], args[1], args[2], args[3]
    blank = args[4] if len(args) > 4 else 0
    zero_infinity = args[5] if len(args) > 5 else False
    ld = _dd(logp)  # (T, N, C)
    t_steps, n, _ = ld.hi.shape
    device = ld.hi.device
    if targets.dim() == 1:
        # Concatenated form: repack into a padded (N, L) tensor.
        tl = target_lengths.cpu().tolist()
        l_max = max(tl) if tl else 0
        packed = torch.zeros(n, l_max, dtype=targets.dtype, device=device)
        pos = 0
        for i, l in enumerate(tl):
            packed[i, :l] = targets[pos : pos + l]
            pos += l
        targets = packed
    l_max = targets.size(1)
    s = 2 * l_max + 1
    ext = torch.full((n, s), blank, dtype=torch.int64, device=device)
    ext[:, 1::2] = targets
    tlen = target_lengths.to(device)
    ilen = input_lengths.to(device)
    valid_s = (
        torch.arange(s, device=device).unsqueeze(0) <= (2 * tlen).unsqueeze(1)
    )
    skip_ok = torch.zeros(n, s, dtype=torch.bool, device=device)
    skip_ok[:, 2:] = (ext[:, 2:] != blank) & (ext[:, 2:] != ext[:, :-2])

    ninf = torch.full((n, s), -torch.inf, dtype=torch.float64, device=device)
    neg_inf_dd = DD(ninf, torch.zeros_like(ninf))

    def emit(t):
        lt = DD(ld.hi[t], ld.lo[t])
        return DD(
            torch.gather(lt.hi, 1, ext), torch.gather(lt.lo, 1, ext)
        )

    def shift(a: DD, by: int) -> DD:
        hi = torch.cat([ninf[:, :by], a.hi[:, :-by]], dim=1) if by else a.hi
        lo = torch.cat([torch.zeros_like(ninf[:, :by]), a.lo[:, :-by]], dim=1) if by else a.lo
        return DD(hi, lo)

    def lse3(a: DD, b: DD, c: DD) -> DD:
        m = core._where_dd(core.gt(a, b), a, b)
        m = core._where_dd(core.gt(m, c), m, c)
        finite = ~(torch.isinf(m.hi) & (m.hi < 0))
        m_safe = DD(torch.where(finite, m.hi, torch.zeros_like(m.hi)), m.lo)
        total = core.add(
            core.add(
                mathfn.exp(mathfn._shift_neg_inf_safe(a, m_safe)),
                mathfn.exp(mathfn._shift_neg_inf_safe(b, m_safe)),
            ),
            mathfn.exp(mathfn._shift_neg_inf_safe(c, m_safe)),
        )
        r = core.add(m_safe, mathfn.log(total))
        fill = DD(torch.full_like(m.hi, -torch.inf), torch.zeros_like(m.lo))
        return core._where_dd(finite, r, fill)

    alpha = neg_inf_dd
    e0 = emit(0)
    init_mask = torch.zeros(n, s, dtype=torch.bool, device=device)
    init_mask[:, 0] = True
    init_mask[:, 1] = tlen > 0
    alpha = core._where_dd(init_mask, e0, alpha)
    for t in range(1, t_steps):
        a1 = shift(alpha, 1)
        a2 = core._where_dd(skip_ok, shift(alpha, 2), neg_inf_dd)
        new = core.add(lse3(alpha, a1, a2), emit(t))
        new = core._where_dd(valid_s, new, neg_inf_dd)
        active = (t < ilen).unsqueeze(1).expand(n, s)
        alpha = core._where_dd(active, new, alpha)
    ar = torch.arange(n, device=device)
    idx_last = 2 * tlen
    idx_prev = torch.clamp(2 * tlen - 1, min=0)
    l1 = DD(alpha.hi[ar, idx_last], alpha.lo[ar, idx_last])
    l2 = DD(alpha.hi[ar, idx_prev], alpha.lo[ar, idx_prev])
    l2 = core._where_dd(tlen > 0, l2, DD(
        torch.full_like(l1.hi, -torch.inf), torch.zeros_like(l1.hi)
    ))
    stacked = DD(torch.stack([l1.hi, l2.hi], 1), torch.stack([l1.lo, l2.lo], 1))
    pad3 = DD(
        torch.full_like(stacked.hi[:, :1], -torch.inf),
        torch.zeros_like(stacked.lo[:, :1]),
    )
    total = lse3(
        DD(stacked.hi[:, 0], stacked.lo[:, 0]),
        DD(stacked.hi[:, 1], stacked.lo[:, 1]),
        DD(pad3.hi[:, 0], pad3.lo[:, 0]),
    )
    nll = core.neg(total)
    if zero_infinity:
        inf_mask = torch.isinf(nll.hi)
        nll = core._where_dd(
            inf_mask, DD(torch.zeros_like(nll.hi), torch.zeros_like(nll.lo)), nll
        )
    log_alpha = torch.zeros(n, t_steps, s, dtype=torch.float64, device=device)
    return _wrap(nll), log_alpha


# ------------------------------------------------------------- interpolate


def _upsample_nearest_h(func, args, kwargs):
    # Nearest modes only gather: probing the plain op with flat source
    # indices recovers ATen's exact index selection for every argument
    # combination (size vs. scale_factor, exact variants, all ranks).
    x = args[0]
    xd = DD(x._hi, x._lo)
    spatial = xd.hi.shape[2:]
    numel = 1
    for s in spatial:
        numel *= s
    flat = torch.arange(numel, dtype=torch.float64, device=xd.hi.device)
    src = func(flat.reshape(1, 1, *spatial), *args[1:], **kwargs)
    idx = src.reshape(-1).to(torch.int64)
    n, c = xd.hi.shape[:2]
    out_sp = src.shape[2:]
    hi = xd.hi.reshape(n, c, -1).index_select(2, idx).reshape(n, c, *out_sp)
    lo = xd.lo.reshape(n, c, -1).index_select(2, idx).reshape(n, c, *out_sp)
    return DDTensor(hi, lo)


def _upsample_weighted_h(func, args, kwargs):
    # The weighted modes (linear/bilinear/trilinear/bicubic and the -aa
    # variants) are separable linear maps per spatial axis. Probing the
    # plain op with an identity basis on the channel axis (other axes of
    # size 1) yields ATen's exact float64 weight matrix for that axis; the
    # contraction with the input is then done in DD via mm.
    x = args[0]
    r = DD(x._hi, x._lo)
    out_size = list(args[1])
    align_corners = args[2]
    d = len(out_size)
    scales = list(args[3:]) + [None] * (d - len(args[3:]))
    for a in range(d):
        cur = list(r.hi.shape[2:])
        in_a = cur[a]
        out_a = out_size[a]
        # Basis images stacked on the batch axis; the other axes keep their
        # current size and map to themselves (identity resampling is exact,
        # so it cannot contaminate the probed axis). Degenerate size-1 axes
        # must be avoided: the -aa kernels return wrong weights for them.
        eye = torch.eye(in_a, dtype=torch.float64, device=r.hi.device)
        shape = [in_a, 1] + [1] * d
        shape[2 + a] = in_a
        probe = eye.reshape(shape).expand(in_a, 1, *cur).contiguous()
        p_out = list(cur)
        p_out[a] = out_a
        p_scales = [scales[j] if j == a else None for j in range(d)]
        w = func(probe, p_out, align_corners, *p_scales)
        sel = [slice(None), 0] + [0] * d
        sel[2 + a] = slice(None)
        wm = w[tuple(sel)].contiguous()  # weight[source, dest], (in_a, out_a)
        perm = list(range(r.hi.dim()))
        perm.append(perm.pop(2 + a))
        hi_p = r.hi.permute(perm)
        lo_p = r.lo.permute(perm)
        lead = hi_p.shape[:-1]
        m = 1
        for s in lead:
            m *= s
        prod = core.mm(
            DD(hi_p.reshape(m, in_a), lo_p.reshape(m, in_a)),
            DD(wm, torch.zeros_like(wm)),
        )
        inv = [0] * len(perm)
        for i, p in enumerate(perm):
            inv[p] = i
        r = DD(
            prod.hi.reshape(*lead, out_a).permute(inv),
            prod.lo.reshape(*lead, out_a).permute(inv),
        )
    return DDTensor(r.hi.contiguous(), r.lo.contiguous())


# ------------------------------------------------------------- grid_sample


def _gs_unnormalize(coord, size, align_corners):
    if align_corners:
        return (coord + 1.0) / 2.0 * (size - 1)
    return ((coord + 1.0) * size - 1.0) / 2.0


def _gs_reflect(x, twice_low, twice_high):
    if twice_low == twice_high:
        return torch.zeros_like(x)
    mn = twice_low / 2.0
    span = (twice_high - twice_low) / 2.0
    xa = (x - mn).abs()
    extra = torch.fmod(xa, span)
    flips = torch.floor(xa / span)
    even = torch.fmod(flips, 2.0) == 0
    return torch.where(even, extra + mn, span - extra + mn)


def _gs_compute(coord, size, padding_mode, align_corners):
    """ATen grid_sampler coordinate pipeline: unnormalize, then the
    padding transform (border clamp / reflect + clamp; zeros untouched)."""
    x = _gs_unnormalize(coord, size, align_corners)
    if padding_mode == 1:  # border
        x = x.clamp(0.0, float(size - 1))
    elif padding_mode == 2:  # reflection
        if align_corners:
            x = _gs_reflect(x, 0.0, 2.0 * (size - 1))
        else:
            x = _gs_reflect(x, -1.0, 2.0 * size - 1.0)
        x = x.clamp(0.0, float(size - 1))
    return x


def _gs_gather(xd, lin, n, c, out_sp):
    q = 1
    for s in out_sp:
        q *= s
    idx = lin.reshape(n, 1, q).expand(n, c, q)
    hi = xd.hi.reshape(n, c, -1).gather(2, idx).reshape(n, c, *out_sp)
    lo = xd.lo.reshape(n, c, -1).gather(2, idx).reshape(n, c, *out_sp)
    return DD(hi, lo)


def _grid_sampler_math(xd, grid, interp, padding, align_corners):
    """Shared 2-D/3-D grid sampler. Coordinates and their fractional parts
    follow ATen's float64 formulas; the tap combination runs in DD."""
    n, c = xd.hi.shape[:2]
    sizes = list(xd.hi.shape[2:])  # (H, W) or (D, H, W)
    nd = len(sizes)
    out_sp = grid.shape[1:-1]
    # grid's last dim orders coordinates x, y[, z] = reversed spatial axes.
    coords = [
        grid[..., nd - 1 - a].to(torch.float64) for a in range(nd)
    ]  # per spatial axis
    strides = [1] * nd
    for a in range(nd - 2, -1, -1):
        strides[a] = strides[a + 1] * sizes[a + 1]
    zero = DD(
        torch.zeros(n, *out_sp, dtype=torch.float64, device=xd.hi.device),
        torch.zeros(n, *out_sp, dtype=torch.float64, device=xd.hi.device),
    )
    one = torch.ones_like(zero.hi)

    def accumulate(tap_indices, weight_dd, valid):
        lin = torch.zeros_like(tap_indices[0])
        for a in range(nd):
            lin = lin + tap_indices[a].clamp(0, sizes[a] - 1) * strides[a]
        v = _gs_gather(xd, lin, n, c, out_sp)
        term = core.mul(v, DD(weight_dd.hi.unsqueeze(1), weight_dd.lo.unsqueeze(1)))
        keep = valid.unsqueeze(1)
        return DD(
            torch.where(keep, term.hi, torch.zeros_like(term.hi)),
            torch.where(keep, term.lo, torch.zeros_like(term.lo)),
        )

    if interp == 0:  # bilinear / trilinear
        cs = [_gs_compute(coords[a], sizes[a], padding, align_corners) for a in range(nd)]
        f = [torch.floor(c_) for c_ in cs]
        lam = [cs[a] - f[a] for a in range(nd)]
        base = [f_.to(torch.int64) for f_ in f]
        acc = None
        for corner in range(2**nd):
            w = DD(one, torch.zeros_like(one))
            idxs = []
            valid = torch.ones_like(one, dtype=torch.bool)
            for a in range(nd):
                bit = (corner >> a) & 1
                la = DD(lam[a], torch.zeros_like(lam[a]))
                wa = la if bit else core.sub(DD(one, torch.zeros_like(one)), la)
                w = core.mul(w, wa)
                ia = base[a] + bit
                idxs.append(ia)
                valid &= (ia >= 0) & (ia < sizes[a])
            term = accumulate(idxs, w, valid)
            acc = term if acc is None else core.add(acc, term)
        out = acc
    elif interp == 1:  # nearest (std::nearbyint = round half to even)
        cs = [_gs_compute(coords[a], sizes[a], padding, align_corners) for a in range(nd)]
        idxs = [torch.round(c_).to(torch.int64) for c_ in cs]
        valid = torch.ones_like(one, dtype=torch.bool)
        for a in range(nd):
            valid &= (idxs[a] >= 0) & (idxs[a] < sizes[a])
        out = accumulate(idxs, DD(one, torch.zeros_like(one)), valid)
    else:  # bicubic, 2-D only; taps get the padding transform individually
        assert nd == 2

        def cubic_weights(t):
            # ATen's cubic convolution with A = -0.75, evaluated in f64.
            A = -0.75
            w0 = ((A * (t + 1.0) - 5.0 * A) * (t + 1.0) + 8.0 * A) * (t + 1.0) - 4.0 * A
            w1 = ((A + 2.0) * t - (A + 3.0)) * t * t + 1.0
            u = 1.0 - t
            w2 = ((A + 2.0) * u - (A + 3.0)) * u * u + 1.0
            w3 = ((A * (2.0 - t) - 5.0 * A) * (2.0 - t) + 8.0 * A) * (2.0 - t) - 4.0 * A
            return [w0, w1, w2, w3]

        un = [_gs_unnormalize(coords[a], sizes[a], align_corners) for a in range(2)]
        f = [torch.floor(u_) for u_ in un]
        wts = [cubic_weights(un[a] - f[a]) for a in range(2)]
        acc = None
        for i in range(4):
            for j in range(4):
                tap = [f[0] - 1.0 + i, f[1] - 1.0 + j]
                idxs = []
                valid = torch.ones_like(one, dtype=torch.bool)
                for a in range(2):
                    t_ = tap[a]
                    if padding == 1:
                        t_ = t_.clamp(0.0, float(sizes[a] - 1))
                    elif padding == 2:
                        if align_corners:
                            t_ = _gs_reflect(t_, 0.0, 2.0 * (sizes[a] - 1))
                        else:
                            t_ = _gs_reflect(t_, -1.0, 2.0 * sizes[a] - 1.0)
                        t_ = t_.clamp(0.0, float(sizes[a] - 1))
                    ia = t_.trunc().to(torch.int64)
                    idxs.append(ia)
                    valid &= (t_ >= 0) & (t_ <= sizes[a] - 1)
                w = core.mul_d(
                    DD(wts[0][i], torch.zeros_like(one)), wts[1][j]
                )
                term = accumulate(idxs, w, valid)
                acc = term if acc is None else core.add(acc, term)
        out = acc
    return DDTensor(out.hi, out.lo)


def _grid_sampler_h(func, args, kwargs):
    x, grid = args[0], args[1]
    xd = _promote(x, _find_dd(args[:2]))
    g = grid._hi if isinstance(grid, DDTensor) else grid
    return _grid_sampler_math(xd, g, args[2], args[3], args[4])


def _cudnn_grid_sampler_h(func, args, kwargs):
    # cudnn_grid_sampler is bilinear, zeros padding, align_corners=True.
    x, grid = args[0], args[1]
    xd = _promote(x, _find_dd(args[:2]))
    g = grid._hi if isinstance(grid, DDTensor) else grid
    return _grid_sampler_math(xd, g, 0, 0, True)


_HANDLERS[aten.upsample_nearest1d] = _upsample_nearest_h
_HANDLERS[aten.upsample_nearest2d] = _upsample_nearest_h
_HANDLERS[aten.upsample_nearest3d] = _upsample_nearest_h
_HANDLERS[aten._upsample_nearest_exact1d] = _upsample_nearest_h
_HANDLERS[aten._upsample_nearest_exact2d] = _upsample_nearest_h
_HANDLERS[aten._upsample_nearest_exact3d] = _upsample_nearest_h
_HANDLERS[aten.upsample_linear1d] = _upsample_weighted_h
_HANDLERS[aten.upsample_bilinear2d] = _upsample_weighted_h
_HANDLERS[aten.upsample_trilinear3d] = _upsample_weighted_h
_HANDLERS[aten.upsample_bicubic2d] = _upsample_weighted_h
_HANDLERS[aten._upsample_bilinear2d_aa] = _upsample_weighted_h
_HANDLERS[aten._upsample_bicubic2d_aa] = _upsample_weighted_h
_HANDLERS[aten.grid_sampler_2d] = _grid_sampler_h
_HANDLERS[aten.grid_sampler_3d] = _grid_sampler_h
_HANDLERS[aten.cudnn_grid_sampler] = _cudnn_grid_sampler_h

_HANDLERS[aten.split] = _split_h
_HANDLERS[aten.split_with_sizes] = _split_h
_HANDLERS[aten._safe_softmax] = _safe_softmax_h
_HANDLERS[aten._scaled_dot_product_flash_attention_for_cpu] = _sdpa_flash_cpu_h
_HANDLERS[aten._scaled_dot_product_attention_math] = _sdpa_math_h
_HANDLERS[aten._scaled_dot_product_efficient_attention] = _sdpa_efficient_h
_HANDLERS[aten._embedding_bag] = _embedding_bag_h
_HANDLERS[aten._embedding_bag_forward_only] = _embedding_bag_h
_HANDLERS[aten._ctc_loss] = _ctc_loss_h
_HANDLERS[aten._use_cudnn_ctc_loss] = _use_cudnn_ctc_h
_HANDLERS[aten._use_miopen_ctc_loss] = _use_cudnn_ctc_h
