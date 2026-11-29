"""Shared baseline optimizers for the TITAN benchmark suite."""

from __future__ import annotations

import torch
from torch.optim.optimizer import Optimizer

from titan_optimizer import all_grads_finite, newton_schulz_orthogonalize


class MuonBaseline(Optimizer):
    """Momentum + quintic Newton-Schulz baseline optimizer for matrix/conv weights."""

    def __init__(self, params, lr=1e-3, weight_decay=1e-4, beta=0.95, ns_steps=5):
        super().__init__(params, {"lr": lr, "weight_decay": weight_decay})
        self.beta = beta
        self.ns_steps = ns_steps

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        dense_grads = [
            p.grad
            for group in self.param_groups
            for p in group["params"]
            if p.grad is not None
        ]
        if not dense_grads:
            return loss
        all_finite = all_grads_finite(dense_grads)
        for group in self.param_groups:
            lr, wd = group["lr"], group["weight_decay"]
            for p in group["params"]:
                g = p.grad
                if g is None or (not all_finite and not torch.isfinite(g).all()):
                    continue
                st = self.state[p]
                if not st:
                    st["step"] = 0
                    st["mom"] = torch.zeros_like(p)
                st["step"] += 1
                st["mom"].mul_(self.beta).add_(g, alpha=1 - self.beta)
                if p.ndim >= 2:
                    mat = st["mom"].reshape(st["mom"].shape[0], -1)
                    orth = newton_schulz_orthogonalize(mat, steps=self.ns_steps)
                    scale = max(1.0, mat.shape[0] / max(1, mat.shape[1])) ** 0.5
                    update = (orth * scale).reshape_as(p)
                else:
                    update = st["mom"]
                if wd:
                    p.mul_(1 - lr * wd)
                p.add_(update, alpha=-lr)
        return loss
