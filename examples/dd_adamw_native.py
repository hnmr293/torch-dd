"""AdamW built on torch-dd's low-level functional layer, for speed.

Identical math to ``dd_adamw.DDAdamW`` but operates on the internal DD pair
type (``torch_dd.core``) instead of DDTensor, skipping the per-operation
``__torch_dispatch__`` and running ~1.8x faster per step on CUDA. It reaches
into torch-dd internals, so prefer ``dd_adamw.DDAdamW`` unless the optimizer
step is a measured bottleneck.
"""

from __future__ import annotations

from typing import cast

import torch

from torch_dd import DDTensor
from torch_dd import core
from torch_dd.core import _DD


def _scale(x: _DD, c: float) -> _DD:
    return core.mul_d(x, torch.full_like(x.hi, float(c)))


def _div_scalar(x: _DD, c: float) -> _DD:
    return core.div(x, _DD(torch.full_like(x.hi, float(c)), torch.zeros_like(x.lo)))


class DDAdamW:
    """AdamW with double-double state, mirroring torch.optim.AdamW; consumes
    the ``DDTensor`` ``.grad`` in DD. Same interface as dd_adamw.DDAdamW."""

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
    ):
        self._params: list[DDTensor] = list(params)
        if not self._params:
            raise ValueError("DDAdamW got an empty parameter list")
        for p in self._params:
            if not isinstance(p, DDTensor):
                raise TypeError("DDAdamW parameters must be DDTensor leaves")
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.t = 0
        self._m = [
            _DD(torch.zeros_like(p.hi), torch.zeros_like(p.lo)) for p in self._params
        ]
        self._v = [
            _DD(torch.zeros_like(p.hi), torch.zeros_like(p.lo)) for p in self._params
        ]

    def zero_grad(self) -> None:
        for p in self._params:
            p.grad = None

    @torch.no_grad()
    def step(self) -> None:
        self.t += 1
        bias1 = 1.0 - self.beta1**self.t
        bias2 = 1.0 - self.beta2**self.t
        for i, p in enumerate(self._params):
            if p.grad is None:
                continue
            grad = cast(DDTensor, p.grad)
            g = _DD(grad.hi, grad.lo)
            m = core.add(_scale(self._m[i], self.beta1), _scale(g, 1.0 - self.beta1))
            v = core.add(
                _scale(self._v[i], self.beta2),
                _scale(core.mul(g, g), 1.0 - self.beta2),
            )
            self._m[i] = m
            self._v[i] = v
            m_hat = _div_scalar(m, bias1)
            v_hat = _div_scalar(v, bias2)
            denom = core.add_d(core.sqrt(v_hat), torch.full_like(v_hat.hi, self.eps))
            update = core.div(m_hat, denom)
            theta = _DD(p.hi, p.lo)
            # Decoupled weight decay: wd*theta joins the update, not the grad.
            step = _scale(core.add(update, _scale(theta, self.weight_decay)), self.lr)
            new = core.sub(theta, step)
            p.hi.copy_(new.hi)
            p.lo.copy_(new.lo)
