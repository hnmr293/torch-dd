"""Tensor-creation functions that build DDTensors, mirroring the torch.* API.

The value-filling factories (zeros/ones/full/eye/rand/...) set lo = 0, since
their values are exactly representable in float64. arange/linspace/logspace
evaluate the grid in double-double, so the points carry sub-float64 accuracy.
"""

from __future__ import annotations

import torch
from torch import Tensor

from . import core, mathfn
from .core import _DD
from .tensor import DDTensor


def tensor(data, *, device=None, requires_grad: bool = False) -> DDTensor:
    """DDTensor (lo = 0) from array-like data or a floating tensor."""
    if isinstance(data, DDTensor):
        return DDTensor(data.hi.clone(), data.lo.clone(), requires_grad=requires_grad)
    t = torch.as_tensor(data, device=device)
    if not t.dtype.is_floating_point:
        raise TypeError(f"expected floating-point data (got: {t.dtype})")
    hi = t.detach().to(dtype=torch.float64, copy=True)
    return DDTensor(hi, torch.zeros_like(hi), requires_grad=requires_grad)


def as_tensor(data, *, device=None) -> DDTensor:
    """Like `tensor`, but reuse the data (no copy) when it is already float64."""
    if isinstance(data, DDTensor):
        return data
    t = torch.as_tensor(data, device=device)
    if not t.dtype.is_floating_point:
        raise TypeError(f"expected floating-point data (got: {t.dtype})")
    hi = t.to(dtype=torch.float64)
    return DDTensor(hi, torch.zeros_like(hi))


def from_numpy(ndarray) -> DDTensor:
    """DDTensor (lo = 0) from a NumPy array."""
    hi = torch.from_numpy(ndarray).to(dtype=torch.float64)
    return DDTensor(hi, torch.zeros_like(hi))


def _filled(hi: Tensor, requires_grad: bool) -> DDTensor:
    return DDTensor(hi, torch.zeros_like(hi), requires_grad=requires_grad)


def zeros(*size, device=None, requires_grad: bool = False) -> DDTensor:
    return _filled(
        torch.zeros(*size, dtype=torch.float64, device=device), requires_grad
    )


def ones(*size, device=None, requires_grad: bool = False) -> DDTensor:
    return _filled(torch.ones(*size, dtype=torch.float64, device=device), requires_grad)


def empty(*size, device=None, requires_grad: bool = False) -> DDTensor:
    return _filled(
        torch.empty(*size, dtype=torch.float64, device=device), requires_grad
    )


def full(size, fill_value, *, device=None, requires_grad: bool = False) -> DDTensor:
    hi = torch.full(size, float(fill_value), dtype=torch.float64, device=device)
    return _filled(hi, requires_grad)


def eye(n, m=None, *, device=None, requires_grad: bool = False) -> DDTensor:
    if m is None:
        hi = torch.eye(n, dtype=torch.float64, device=device)
    else:
        hi = torch.eye(n, m, dtype=torch.float64, device=device)
    return _filled(hi, requires_grad)


def zeros_like(input: DDTensor, *, requires_grad: bool = False) -> DDTensor:
    return _filled(torch.zeros_like(input.hi), requires_grad)


def ones_like(input: DDTensor, *, requires_grad: bool = False) -> DDTensor:
    return _filled(torch.ones_like(input.hi), requires_grad)


def empty_like(input: DDTensor, *, requires_grad: bool = False) -> DDTensor:
    return _filled(torch.empty_like(input.hi), requires_grad)


def full_like(input: DDTensor, fill_value, *, requires_grad: bool = False) -> DDTensor:
    return _filled(torch.full_like(input.hi, float(fill_value)), requires_grad)


def rand(*size, generator=None, device=None, requires_grad: bool = False) -> DDTensor:
    hi = torch.rand(*size, generator=generator, dtype=torch.float64, device=device)
    return _filled(hi, requires_grad)


def randn(*size, generator=None, device=None, requires_grad: bool = False) -> DDTensor:
    hi = torch.randn(*size, generator=generator, dtype=torch.float64, device=device)
    return _filled(hi, requires_grad)


def rand_like(input: DDTensor, *, requires_grad: bool = False) -> DDTensor:
    return _filled(torch.rand_like(input.hi), requires_grad)


def randn_like(input: DDTensor, *, requires_grad: bool = False) -> DDTensor:
    return _filled(torch.randn_like(input.hi), requires_grad)


def normal(
    mean, std, size, *, generator=None, device=None, requires_grad: bool = False
) -> DDTensor:
    n = torch.randn(size, generator=generator, dtype=torch.float64, device=device)
    return _filled(float(std) * n + float(mean), requires_grad)


def _scalar_dd(value, device) -> _DD:
    return core.from_tensor(
        torch.tensor(float(value), dtype=torch.float64, device=device)
    )


def arange(
    start, end=None, step=1, *, device=None, requires_grad: bool = False
) -> DDTensor:
    """DD-evaluated arange: element k is start + k*step in double-double."""
    if end is None:
        start, end = 0.0, start
    n = torch.arange(start, end, step).numel()
    idx = torch.arange(n, dtype=torch.float64, device=device)
    prod = core.mul_d(core.from_tensor(idx), torch.full_like(idx, float(step)))
    res = core.add_d(prod, torch.full_like(idx, float(start)))
    return DDTensor(res.hi, res.lo, requires_grad=requires_grad)


def linspace(
    start, end, steps, *, device=None, requires_grad: bool = False
) -> DDTensor:
    """DD-evaluated linspace: the grid points carry sub-float64 accuracy."""
    if steps < 0:
        raise ValueError(f"number of steps must be non-negative (got {steps})")
    if steps == 0:
        empty_ = torch.empty(0, dtype=torch.float64, device=device)
        return DDTensor(empty_, torch.zeros_like(empty_), requires_grad=requires_grad)
    if steps == 1:
        hi = torch.full((1,), float(start), dtype=torch.float64, device=device)
        return DDTensor(hi, torch.zeros_like(hi), requires_grad=requires_grad)
    idx = torch.arange(steps, dtype=torch.float64, device=device)
    delta = core.sub(_scalar_dd(end, device), _scalar_dd(start, device))
    step_dd = core.div(delta, _scalar_dd(steps - 1, device))
    prod = core.mul(
        core.from_tensor(idx),
        _DD(step_dd.hi.expand_as(idx), step_dd.lo.expand_as(idx)),
    )
    res = core.add_d(prod, torch.full_like(idx, float(start)))
    res.hi[-1] = float(end)  # torch pins the final point exactly to end
    res.lo[-1] = 0.0
    return DDTensor(res.hi, res.lo, requires_grad=requires_grad)


def logspace(
    start, end, steps, base=10.0, *, device=None, requires_grad: bool = False
) -> DDTensor:
    """DD-evaluated logspace: base ** linspace(start, end, steps)."""
    lin = linspace(start, end, steps, device=device)
    if steps == 0:
        return DDTensor(lin.hi, lin.lo, requires_grad=requires_grad)
    log_base = mathfn.log(_scalar_dd(base, device))
    exponent = core.mul(
        _DD(lin.hi, lin.lo),
        _DD(log_base.hi.expand_as(lin.hi), log_base.lo.expand_as(lin.hi)),
    )
    res = mathfn.exp(exponent)
    return DDTensor(res.hi, res.lo, requires_grad=requires_grad)
