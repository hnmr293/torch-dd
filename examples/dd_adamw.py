"""AdamW optimizer that keeps its whole state in double-double precision.

The moment estimates (m, v) and the parameters are stored and updated with
torch-dd's ~106-bit arithmetic, so the running averages do not accumulate the
float64 rounding drift that a plain optimizer suffers over many steps. The
update follows the standard AdamW rule (Loshchilov & Hutter, 2019) with
decoupled weight decay:

    m = b1 m + (1 - b1) g
    v = b2 v + (1 - b2) g^2
    m_hat = m / (1 - b1^t),   v_hat = v / (1 - b2^t)
    theta = theta - lr * (m_hat / (sqrt(v_hat) + eps) + wd * theta)

Every parameter must be a `DDTensor` leaf; after `loss.backward()` its `.grad`
is itself a `DDTensor`, and this optimizer consumes it in DD.
"""

from __future__ import annotations

from typing import cast

import torch

import torch_dd as dd
from torch_dd import DD, DDTensor


def _scale(x: DD, c: float) -> DD:
    """x * c for a python-float scalar (exact-rounded f64 constant in DD)."""
    return dd.mul_d(x, torch.full_like(x.hi, float(c)))


def _div_scalar(x: DD, c: float) -> DD:
    """x / c in DD (more accurate than multiplying by the f64 reciprocal)."""
    return dd.div(x, DD(torch.full_like(x.hi, float(c)), torch.zeros_like(x.lo)))


class DDAdamW:
    """AdamW with double-double state. Mirrors the torch.optim.AdamW math.

    Args mirror torch.optim.AdamW: ``lr``, ``betas``, ``eps``,
    ``weight_decay``. ``params`` is any iterable of ``DDTensor`` leaves.
    """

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
            DD(torch.zeros_like(p.hi), torch.zeros_like(p.lo)) for p in self._params
        ]
        self._v = [
            DD(torch.zeros_like(p.hi), torch.zeros_like(p.lo)) for p in self._params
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
            grad = p.grad
            if grad is None:
                continue
            grad = cast(DDTensor, grad)  # backward produces DDTensor grads
            g = DD(grad.hi, grad.lo)
            # Running moments, accumulated in DD so old contributions do not
            # decay into float64 rounding noise.
            m = dd.add(_scale(self._m[i], self.beta1), _scale(g, 1.0 - self.beta1))
            v = dd.add(
                _scale(self._v[i], self.beta2),
                _scale(dd.mul(g, g), 1.0 - self.beta2),
            )
            self._m[i] = m
            self._v[i] = v
            m_hat = _div_scalar(m, bias1)
            v_hat = _div_scalar(v, bias2)
            denom = dd.add_d(dd.sqrt(v_hat), torch.full_like(v_hat.hi, self.eps))
            update = dd.div(m_hat, denom)
            theta = DD(p.hi, p.lo)
            # Decoupled weight decay: the wd*theta term is added to the update
            # rather than to the gradient.
            step = _scale(dd.add(update, _scale(theta, self.weight_decay)), self.lr)
            new = dd.sub(theta, step)
            # p.hi / p.lo are the parameter's storage tensors; copy in place.
            p.hi.copy_(new.hi)
            p.lo.copy_(new.lo)
