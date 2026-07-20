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
    if kwargs.get("dtype") not in (None, torch.float64):
        raise NotImplementedError("sum with dtype conversion is not supported")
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
    if kwargs.get("dtype") not in (None, torch.float64):
        raise TypeError(
            "DDTensor cannot be converted to another dtype; use .hi for a "
            "float64 approximation"
        )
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
_HANDLERS[aten.exp] = _unary(mathfn.exp)
_HANDLERS[aten.log] = _unary(mathfn.log)
_HANDLERS[aten.sin] = _unary(mathfn.sin)
_HANDLERS[aten.cos] = _unary(mathfn.cos)
_HANDLERS[aten.tan] = _unary(mathfn.tan)
_HANDLERS[aten.sinh] = _unary(mathfn.sinh)
_HANDLERS[aten.cosh] = _unary(mathfn.cosh)
_HANDLERS[aten.tanh] = _unary(mathfn.tanh)
_HANDLERS[aten.rsqrt] = _unary(mathfn.rsqrt)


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
