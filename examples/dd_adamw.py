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

from torch_dd import DDTensor, ddtensor


class DDAdamW:
    """AdamW with double-double state, mirroring torch.optim.AdamW. ``params``
    is any iterable of ``DDTensor`` leaves; their ``.grad`` after backward is a
    ``DDTensor`` and is consumed in DD."""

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
        self._m = [ddtensor(torch.zeros_like(p.hi)) for p in self._params]
        self._v = [ddtensor(torch.zeros_like(p.hi)) for p in self._params]

    def zero_grad(self) -> None:
        for p in self._params:
            p.grad = None

    @torch.no_grad()
    def step(self) -> None:
        self.t += 1
        b1, b2 = self.beta1, self.beta2
        bias1 = 1.0 - b1**self.t
        bias2 = 1.0 - b2**self.t
        for i, p in enumerate(self._params):
            g = p.grad
            if g is None:
                continue
            # torch operator stubs type these results as Tensor; at runtime
            # DDTensor's __torch_dispatch__ keeps them DDTensors.
            m = cast(DDTensor, b1 * self._m[i] + (1.0 - b1) * g)
            v = cast(DDTensor, b2 * self._v[i] + (1.0 - b2) * (g * g))
            self._m[i] = m
            self._v[i] = v
            update = (m / bias1) / (torch.sqrt(v / bias2) + self.eps)
            # Decoupled weight decay: wd*theta joins the update, not the grad.
            new = cast(DDTensor, p - self.lr * (update + self.weight_decay * p))
            p.hi.copy_(new.hi)
            p.lo.copy_(new.lo)
