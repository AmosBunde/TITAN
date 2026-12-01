"""Shared baseline optimizers and optimizer factories for the TITAN benchmark suite."""

from __future__ import annotations

import math

import torch
from torch.optim.optimizer import Optimizer

from titan_optimizer import TITAN, all_grads_finite, newton_schulz_orthogonalize

_DEFAULT_EMBEDDING_EXCLUDE_PATTERNS = (
    "embedding",
    "embed_tokens",
    "token_emb",
    "pos_emb",
    "cls_token",
    "class_token",
    "wte",
    "wpe",
)


class MuonBaseline(Optimizer):
    """Legacy raw Muon baseline (orthogonalizes all >=2D tensors; raw momentum on 1D)."""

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


class MuonWithAuxAdam(Optimizer):
    """
    Muon optimizer paired with its recommended auxiliary AdamW groups.

    Following the Muon reference recipe, hidden weight matrices (2D tensors, and >=2D
    convolutional kernels when `conv_mode=True`) use momentum + Newton-Schulz
    orthogonalization (`use_muon=True`), while embeddings, output classifier/LM heads,
    and 1D bias/normalization parameters use bias-corrected FP32 AdamW (`use_muon=False`).
    """

    def __init__(
        self,
        params,
        lr=1e-3,
        weight_decay=1e-4,
        beta=0.95,
        ns_steps=5,
        adam_lr=None,
        adam_betas=(0.9, 0.999),
        adam_eps=1e-8,
        conv_mode=True,
    ):
        if lr <= 0:
            raise ValueError("lr must be positive.")
        if adam_lr is not None and adam_lr <= 0:
            raise ValueError("adam_lr must be positive.")
        if weight_decay < 0:
            raise ValueError("weight_decay must be non-negative.")
        if not (0.0 <= beta < 1.0):
            raise ValueError("beta must be in [0, 1).")
        if not (0.0 <= adam_betas[0] < 1.0 and 0.0 <= adam_betas[1] < 1.0):
            raise ValueError("adam_betas must be in [0, 1).")
        if adam_eps <= 0:
            raise ValueError("adam_eps must be positive.")

        defaults = {
            "lr": float(lr),
            "weight_decay": float(weight_decay),
            "use_muon": True,
            "conv_mode": bool(conv_mode),
        }
        super().__init__(params, defaults)
        self.beta = float(beta)
        self.ns_steps = int(ns_steps)
        self.adam_lr = float(lr if adam_lr is None else adam_lr)
        self.adam_beta1, self.adam_beta2 = float(adam_betas[0]), float(adam_betas[1])
        self.adam_eps = float(adam_eps)
        self.conv_mode = bool(conv_mode)

        for group in self.param_groups:
            group.setdefault("use_muon", True)
            group.setdefault("conv_mode", bool(conv_mode))
            if not group["use_muon"] and adam_lr is not None and "lr" not in group:
                group["lr"] = self.adam_lr

    @staticmethod
    def build_param_groups(
        model,
        lr=1e-3,
        adam_lr=None,
        weight_decay=1e-4,
        conv_mode=True,
        exclude_embeddings=True,
        exclude_heads=True,
        exclude_names=_DEFAULT_EMBEDDING_EXCLUDE_PATTERNS,
    ):
        """Partition model parameters into Muon matrix groups and auxiliary AdamW groups."""
        titan_groups = TITAN.build_param_groups(
            model,
            weight_decay=weight_decay,
            conv_mode=conv_mode,
            exclude_embeddings=exclude_embeddings,
            exclude_heads=exclude_heads,
            exclude_names=exclude_names,
        )
        aux_lr = float(lr if adam_lr is None else adam_lr)
        muon_groups = []
        for grp in titan_groups:
            is_muon = bool(grp.get("matrix_mode", False))
            muon_groups.append(
                {
                    "params": grp["params"],
                    "lr": float(lr if is_muon else aux_lr),
                    "weight_decay": float(weight_decay),
                    "use_muon": is_muon,
                    "conv_mode": bool(conv_mode) if is_muon else False,
                }
            )
        return muon_groups

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        dense_grads = []
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.grad.is_sparse:
                    raise RuntimeError("MuonWithAuxAdam requires dense gradients.")
                dense_grads.append(p.grad)
        if not dense_grads:
            return loss

        all_finite = all_grads_finite(dense_grads)
        for group in self.param_groups:
            lr = group["lr"]
            wd = group["weight_decay"]
            group_muon = bool(group.get("use_muon", True))
            group_conv = bool(group.get("conv_mode", self.conv_mode))

            for p in group["params"]:
                g = p.grad
                if g is None or (not all_finite and not torch.isfinite(g).all()):
                    continue

                is_matrix = p.ndim == 2 or (group_conv and p.ndim > 2)
                use_muon = group_muon and is_matrix
                st = self.state[p]

                if use_muon:
                    if not st or "mom" not in st:
                        st["step"] = 0
                        st["mom"] = torch.zeros_like(
                            p, dtype=torch.float32, memory_format=torch.preserve_format
                        )
                    st["step"] += 1
                    g32 = g.float()
                    mom = st["mom"]
                    mom.mul_(self.beta).add_(g32, alpha=1.0 - self.beta)
                    mat = mom.reshape(mom.shape[0], -1) if mom.ndim > 2 else mom
                    orth = newton_schulz_orthogonalize(
                        mat, steps=self.ns_steps, eps=self.adam_eps
                    ).float()
                    scale = math.sqrt(max(1.0, mat.shape[0] / max(1, mat.shape[1])))
                    update = (orth * scale).reshape_as(p)
                else:
                    if not st or "m" not in st:
                        st["step"] = 0
                        st["m"] = torch.zeros_like(
                            p, dtype=torch.float32, memory_format=torch.preserve_format
                        )
                        st["v"] = torch.zeros_like(
                            p, dtype=torch.float32, memory_format=torch.preserve_format
                        )
                    st["step"] += 1
                    t = st["step"]
                    g32 = g.float()
                    m, v = st["m"], st["v"]
                    m.mul_(self.adam_beta1).add_(g32, alpha=1.0 - self.adam_beta1)
                    v.mul_(self.adam_beta2).addcmul_(
                        g32, g32, value=1.0 - self.adam_beta2
                    )
                    m_hat = m / (1.0 - self.adam_beta1**t)
                    v_hat = v / (1.0 - self.adam_beta2**t)
                    update = m_hat / (v_hat.sqrt() + self.adam_eps)

                if wd:
                    p.mul_(1.0 - lr * wd)
                p.add_(update.to(dtype=p.dtype), alpha=-lr)

        return loss


def build_benchmark_optimizer(
    name: str,
    model: torch.nn.Module,
    conv_mode: bool = True,
    hparams: dict | None = None,
    lr_override: float | None = None,
    wd_override: float | None = None,
    default_sgd_lr: float = 0.1,
) -> Optimizer:
    """Shared factory constructing TITAN or any benchmark baseline from hyperparameter dicts."""
    k = name.lower()
    cfg = (hparams or {}).get(k, {})
    if k == "titan":
        use_lr = cfg.get("lr", 1e-3) if lr_override is None else lr_override
        use_wd = cfg.get("weight_decay", 0.01) if wd_override is None else wd_override
        groups = TITAN.build_param_groups(
            model,
            weight_decay=use_wd,
            conv_mode=conv_mode,
            exclude_names=_DEFAULT_EMBEDDING_EXCLUDE_PATTERNS,
        )
        return TITAN(
            groups,
            lr=use_lr,
            weight_decay=use_wd,
            betas=(cfg.get("beta1", cfg.get("beta", 0.9)), cfg.get("beta2", 0.999)),
            eps=cfg.get("eps", 1e-8),
            ns_steps=cfg.get("ns_steps", 5),
            conv_mode=conv_mode,
        )
    if k == "muon_adamw":
        use_lr = cfg.get("lr", 1e-3) if lr_override is None else lr_override
        aux_lr = cfg.get("adam_lr", use_lr) if lr_override is None else lr_override
        use_wd = cfg.get("weight_decay", 1e-4) if wd_override is None else wd_override
        groups = MuonWithAuxAdam.build_param_groups(
            model,
            lr=use_lr,
            adam_lr=aux_lr,
            weight_decay=use_wd,
            conv_mode=conv_mode,
        )
        return MuonWithAuxAdam(
            groups,
            lr=use_lr,
            weight_decay=use_wd,
            beta=cfg.get("beta", 0.95),
            ns_steps=cfg.get("ns_steps", 5),
            adam_lr=aux_lr,
            adam_betas=(cfg.get("adam_beta1", 0.9), cfg.get("adam_beta2", 0.999)),
            adam_eps=cfg.get("adam_eps", 1e-8),
            conv_mode=conv_mode,
        )
    params = model.parameters()
    if k == "muon":
        return MuonBaseline(
            params,
            lr=cfg.get("lr", 1e-3) if lr_override is None else lr_override,
            weight_decay=cfg.get("weight_decay", 1e-4) if wd_override is None else wd_override,
            beta=cfg.get("beta", 0.95),
            ns_steps=cfg.get("ns_steps", 5),
        )
    if k == "sgd":
        return torch.optim.SGD(
            params,
            lr=cfg.get("lr", default_sgd_lr) if lr_override is None else lr_override,
            momentum=cfg.get("momentum", 0.9),
            weight_decay=cfg.get("weight_decay", 1e-4) if wd_override is None else wd_override,
        )
    if k == "adam":
        return torch.optim.Adam(
            params,
            lr=cfg.get("lr", 1e-3) if lr_override is None else lr_override,
            weight_decay=cfg.get("weight_decay", 1e-4) if wd_override is None else wd_override,
            betas=(cfg.get("beta1", 0.9), cfg.get("beta2", 0.999)),
        )
    if k == "adamw":
        return torch.optim.AdamW(
            params,
            lr=cfg.get("lr", 1e-3) if lr_override is None else lr_override,
            weight_decay=cfg.get("weight_decay", 1e-4) if wd_override is None else wd_override,
            betas=(cfg.get("beta1", 0.9), cfg.get("beta2", 0.999)),
        )
    raise ValueError(f"Unknown optimizer: {name}")


def build_benchmark_scheduler(
    optimizer: Optimizer,
    scheduler_type: str,
    epochs: int,
    steps_per_epoch: int,
    max_lr: float | None = None,
    warmup_divisor: int = 10,
):
    """Build shared LR scheduler preserving per-param-group LR ratios."""
    group_lrs = [float(g["lr"]) for g in optimizer.param_groups]
    ref_lr = float(max_lr) if max_lr is not None else (group_lrs[0] if group_lrs else 1e-3)
    if scheduler_type == "warmup_cosine":
        warmup_ep = min(5, max(1, epochs // max(1, warmup_divisor)))
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lambda e: (
                (e + 1) / float(warmup_ep)
                if e < warmup_ep
                else 0.5
                * (1.0 + math.cos(math.pi * (e - warmup_ep) / max(1, epochs - warmup_ep)))
            ),
        )
        return scheduler, False
    if scheduler_type == "cosine":
        min_ref = min(group_lrs) if group_lrs else ref_lr
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, epochs), eta_min=min_ref * 1e-2
        )
        return scheduler, False
    if scheduler_type == "onecycle":
        total_steps = max(1, epochs * max(1, steps_per_epoch))
        onecycle_max = (
            group_lrs
            if (max_lr is None and len(group_lrs) > 1)
            else ref_lr
        )
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=onecycle_max,
            total_steps=total_steps,
            pct_start=0.2,
            cycle_momentum=False,
        )
        return scheduler, True
    return None, False
