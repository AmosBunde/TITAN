"""
exp3_ablations_and_sensitivity.py
=================================
STANDALONE SCRIPT 3 (Kaggle 2xT4 GPU / Local Execution)
Paper: TITAN Optimizer (IEEE TPAMI)
Authors: Furqan Yaqub Khan and Tawseef Ayoub Shaikh, Member, IEEE

Zero external local file dependencies.
Executes:
  1. Table IV: Component Ablation Study on CIFAR-10 (ResNet-18) and FMNIST (LeNet-5):
     - TITAN (Full)
     - TITANAdaptive (Eq. 18, alpha = 0.5)
     - - Newton-Schulz
     - - RMS/Polar Norm
     - - Momentum
     - Muon Baseline
  2. Fig. 3(a): Trade-off across Newton-Schulz iteration depth K in {1, 2, 3, 4, 5, 7}.
  3. Fig. 3(b): Learning-rate robustness across eta in {1e-4, 3e-4, 1e-3, 3e-3} for AdamW, Muon, TITAN.
  4. Saves 600-DPI IEEE TPAMI Fig. 3 (PNG + Vector PDF) and Table IV JSON.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from torch import nn
from torch.optim.optimizer import Optimizer

from fast_vision import make_vision_loader
from titan_optimizer import TITAN, newton_schulz_orthogonalize

matplotlib.use("Agg")

import matplotlib.pyplot as plt

_CACHED_DEVICE = None


def get_safe_device() -> torch.device:
    """Safely select CUDA if hardware capability is supported by PyTorch, else CPU."""
    global _CACHED_DEVICE
    if _CACHED_DEVICE is not None:
        return _CACHED_DEVICE
    if torch.cuda.is_available():
        try:
            x = torch.zeros((1,), device="cuda")
            _ = x + 1.0
            del x
            torch.cuda.empty_cache()
            _CACHED_DEVICE = torch.device("cuda:0")
            return _CACHED_DEVICE
        except (RuntimeError, AssertionError, ValueError) as e:
            print(
                f"[Device Guard] CUDA device initialization failed ({e}). Falling back to CPU.",
                flush=True,
            )
            _CACHED_DEVICE = torch.device("cpu")
            return _CACHED_DEVICE
    _CACHED_DEVICE = torch.device("cpu")
    return _CACHED_DEVICE


# ====================== DATASETS ============================================
class OfflineStructuredVisionDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        num_samples=12000,
        channels=3,
        img_size=32,
        num_classes=10,
        train=True,
        seed=42,
    ):
        super().__init__()
        rng = np.random.RandomState(seed + (0 if train else 999))
        protos = rng.normal(
            0, 0.6, size=(num_classes, channels, img_size, img_size)
        ).astype(np.float32)
        labels = rng.randint(0, num_classes, size=(num_samples,), dtype=np.int64)
        noise = rng.normal(
            0, 0.35, size=(num_samples, channels, img_size, img_size)
        ).astype(np.float32)
        self.images = torch.from_numpy(protos[labels] + noise)
        self.targets = torch.from_numpy(labels).long()

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        return self.images[idx], self.targets[idx]


def safe_cifar10(data_dir: str, tr_tf, te_tf, seed: int = 42, quick: bool = False):
    c10_dir = os.path.join(data_dir, "cifar-10-batches-py")
    has_local = os.path.isdir(c10_dir) and any(
        f.startswith("data_batch") for f in os.listdir(c10_dir)
    )
    if quick and not has_local:
        print(
            "[QUICK MODE] Local CIFAR-10 not found; using synthetic vision smoke dataset.",
            flush=True,
        )
        full_tr = OfflineStructuredVisionDataset(2000, 3, 32, 10, True, seed)
        return (
            full_tr,
            full_tr,
            OfflineStructuredVisionDataset(500, 3, 32, 10, False, seed),
        )
    try:
        full_tr = torchvision.datasets.CIFAR10(
            root=data_dir, train=True, download=True, transform=tr_tf
        )
        val_base = torchvision.datasets.CIFAR10(
            root=data_dir, train=True, download=True, transform=te_tf
        )
        te_set = torchvision.datasets.CIFAR10(
            root=data_dir, train=False, download=True, transform=te_tf
        )
        return full_tr, val_base, te_set
    except (RuntimeError, OSError, ValueError) as e:
        print(
            f"\n[OFFLINE FALLBACK] CIFAR-10 download blocked ({type(e).__name__}: {e}). Using synthetic.",
            flush=True,
        )
        n_tr = 2000 if quick else 12000
        n_te = 500 if quick else 2000
        full_tr = OfflineStructuredVisionDataset(n_tr, 3, 32, 10, True, seed)
        return (
            full_tr,
            full_tr,
            OfflineStructuredVisionDataset(n_te, 3, 32, 10, False, seed),
        )


def safe_fmnist(data_dir: str, tr_tf, te_tf, seed: int = 42):
    try:
        full_tr = torchvision.datasets.FashionMNIST(
            root=data_dir, train=True, download=True, transform=tr_tf
        )
        val_base = torchvision.datasets.FashionMNIST(
            root=data_dir, train=True, download=True, transform=te_tf
        )
        te_set = torchvision.datasets.FashionMNIST(
            root=data_dir, train=False, download=True, transform=te_tf
        )
        return full_tr, val_base, te_set
    except (RuntimeError, OSError, ValueError) as e:
        print(
            f"\n[OFFLINE FALLBACK] FMNIST download blocked ({type(e).__name__}: {e}). Using synthetic.",
            flush=True,
        )
        full_tr = OfflineStructuredVisionDataset(12000, 1, 28, 10, True, seed)
        return (
            full_tr,
            full_tr,
            OfflineStructuredVisionDataset(2000, 1, 28, 10, False, seed),
        )


# ====================== OPTIMIZERS ==========================================
class TITANAdaptive(Optimizer):
    """Ablation variant blending TITAN Newton-Schulz and Adam updates."""

    def __init__(
        self,
        params,
        lr=1e-3,
        weight_decay=0.01,
        beta1=0.9,
        beta2=0.999,
        alpha=0.5,
        eps=1e-8,
        ns_steps=5,
        conv_mode=True,
    ):
        super().__init__(params, {"lr": lr, "weight_decay": weight_decay})
        self.beta1 = beta1
        self.beta2 = beta2
        self.alpha = alpha
        self.eps = eps
        self.ns_steps = ns_steps
        self.conv_mode = conv_mode

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, wd = group["lr"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None or not torch.isfinite(p.grad).all():
                    continue
                g = p.grad.float()
                st = self.state[p]
                if not st:
                    st["step"] = 0
                    st["m"] = torch.zeros_like(p, dtype=torch.float32)
                    st["v"] = torch.zeros_like(p, dtype=torch.float32)
                st["step"] += 1
                st["m"].mul_(self.beta1).add_(g, alpha=1.0 - self.beta1)
                st["v"].mul_(self.beta2).addcmul_(g, g, value=1.0 - self.beta2)

                m_hat = st["m"] / (1.0 - self.beta1 ** st["step"])
                v_hat = st["v"] / (1.0 - self.beta2 ** st["step"])
                u_adam = m_hat / (v_hat.sqrt() + self.eps)

                if p.ndim == 2 or (self.conv_mode and p.ndim > 2):
                    mat = st["m"].reshape(st["m"].shape[0], -1) if p.ndim > 2 else st["m"]
                    u_ns = newton_schulz_orthogonalize(
                        mat, steps=self.ns_steps, eps=self.eps
                    ).float()
                    scale = math.sqrt(max(1.0, mat.shape[0] / max(1, mat.shape[1])))
                    u_ns = (u_ns * scale).reshape_as(p)
                else:
                    u_ns = u_adam

                update = self.alpha * u_ns + (1.0 - self.alpha) * u_adam
                if wd:
                    p.mul_(1.0 - lr * wd)
                p.add_(update.to(dtype=p.dtype), alpha=-lr)
        return loss


class MuonBaseline(Optimizer):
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
        for group in self.param_groups:
            lr, wd = group["lr"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None or not torch.isfinite(p.grad).all():
                    continue
                g = p.grad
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


def build_scheduler(
    optimizer: Optimizer,
    scheduler_type: str,
    epochs: int,
    steps_per_epoch: int,
    max_lr: float,
):
    if scheduler_type == "warmup_cosine":
        warmup_ep = min(5, max(1, epochs // 10))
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
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, epochs), eta_min=max_lr * 1e-2
        )
        return scheduler, False
    if scheduler_type == "onecycle":
        total_steps = max(1, epochs * steps_per_epoch)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=max_lr,
            total_steps=total_steps,
            pct_start=0.2,
            cycle_momentum=False,
        )
        return scheduler, True
    return None, False


# ====================== MODELS ==============================================
class BasicBlock(nn.Module):
    def __init__(self, in_p, p, s=1):
        super().__init__()
        self.c1 = nn.Conv2d(in_p, p, 3, stride=s, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(p)
        self.c2 = nn.Conv2d(p, p, 3, stride=1, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(p)
        self.sc = nn.Sequential()
        if s != 1 or in_p != p:
            self.sc = nn.Sequential(
                nn.Conv2d(in_p, p, 1, stride=s, bias=False), nn.BatchNorm2d(p)
            )

    def forward(self, x):
        return F.relu(
            self.b2(self.c2(F.relu(self.b1(self.c1(x)), inplace=True))) + self.sc(x),
            inplace=True,
        )


class ResNet18CIFAR(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.in_p = 64
        self.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.l1 = self._layer(64, 2, 1)
        self.l2 = self._layer(128, 2, 2)
        self.l3 = self._layer(256, 2, 2)
        self.l4 = self._layer(512, 2, 2)
        self.fc = nn.Linear(512, num_classes)

    def _layer(self, p, n, s):
        layers = [BasicBlock(self.in_p, p, s)]
        self.in_p = p
        for _ in range(1, n):
            layers.append(BasicBlock(p, p, 1))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)), inplace=True)
        x = self.l4(self.l3(self.l2(self.l1(x))))
        return self.fc(F.adaptive_avg_pool2d(x, (1, 1)).flatten(1))


class LeNet5(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.c1 = nn.Conv2d(1, 32, 5, padding=2)
        self.b1 = nn.BatchNorm2d(32)
        self.c2 = nn.Conv2d(32, 64, 5, padding=0)
        self.b2 = nn.BatchNorm2d(64)
        self.fc1 = nn.Linear(64 * 5 * 5, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.b1(self.c1(x))), 2)
        x = F.max_pool2d(F.relu(self.b2(self.c2(x))), 2).flatten(1)
        return self.fc3(F.relu(self.fc2(F.relu(self.fc1(x)))))


# ====================== PUBLICATION FIGURE 3 ================================
def save_exp3_publication_figure(output_dir: str, k_sweep: dict, lr_sweep: dict):
    os.makedirs(output_dir, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "stix",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "figure.dpi": 600,
            "savefig.dpi": 600,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(4.6, 5.5), dpi=600)
    fig.subplots_adjust(hspace=0.44, left=0.14, right=0.86, top=0.93, bottom=0.10)

    # Panel 3(a): K-depth sweep
    k_vals = np.array([1, 2, 3, 4, 5, 7])
    has_k = k_sweep and any(str(k) in k_sweep for k in k_vals)
    if has_k:
        avail_k = [k for k in k_vals if str(k) in k_sweep]
        acc_k = np.array([k_sweep[str(k)]["acc"] for k in avail_k])
        time_k = np.array([k_sweep[str(k)]["time_s"] for k in avail_k])

        ax1_r = ax1.twinx()
        l1 = ax1.plot(
            avail_k,
            acc_k,
            "-o",
            color="#00468B",
            lw=2.2,
            markersize=6,
            label="Test Accuracy (%)",
        )
        l2 = ax1_r.plot(
            avail_k,
            time_k,
            "--s",
            color="#D55E00",
            lw=1.9,
            markersize=5.5,
            label="Runtime (s/epoch)",
        )
        if 3 in avail_k:
            idx3 = avail_k.index(3)
            ax1.axvline(3, color="#009E73", ls="-.", lw=1.2)
            ax1.annotate(
                f"Default $K=3$\n({acc_k[idx3]:.2f}%, {time_k[idx3]:.1f}s)",
                xy=(3, acc_k[idx3]),
                xytext=(1.15, max(acc_k) - 0.22),
                fontsize=7.8,
                bbox={
                    "boxstyle": "round,pad=0.28",
                    "facecolor": "#F4F7FB",
                    "edgecolor": "#99B2CC",
                },
                arrowprops={"arrowstyle": "->", "color": "#00468B", "lw": 1.0},
            )
        ax1.set_title(r"(a) Trade-off Across NS Depth $K$ (CIFAR-10)")
        ax1.set_xlabel(r"Newton-Schulz Iteration Depth $K$")
        ax1.set_ylabel("Top-1 Accuracy (%)", color="#00468B")
        ax1_r.set_ylabel("Runtime (s/epoch)", color="#D55E00")
        ax1.set_xticks(avail_k)
        ax1.grid(True, ls="--")
        lines = l1 + l2
        ax1.legend(
            lines, [l.get_label() for l in lines], loc="lower right", fontsize=7.8
        )
    else:
        ax1.text(
            0.5,
            0.5,
            "K-depth sweep recorded during training",
            ha="center",
            va="center",
            transform=ax1.transAxes,
        )

    # Panel 3(b): LR sensitivity (dynamically plotted for all available optimizers and LRs)
    has_lr = lr_sweep and any(len(v) > 0 for v in lr_sweep.values())
    if has_lr:
        opts_order = ["adamw", "muon", "titan"]
        opts_lr = [o for o in opts_order if o in lr_sweep and len(lr_sweep[o]) > 0]
        if not opts_lr:
            opts_lr = [o for o in lr_sweep if len(lr_sweep[o]) > 0]

        num_lrs = max(len(lr_sweep[o]) for o in opts_lr)
        all_lr_labels = [
            r"$10^{-4}$",
            r"$3\times 10^{-4}$",
            r"$10^{-3}$",
            r"$3\times 10^{-3}$",
        ]
        if num_lrs == 2:
            lr_labels = [r"$10^{-4}$", r"$10^{-3}$"]
        elif num_lrs <= len(all_lr_labels):
            lr_labels = all_lr_labels[:num_lrs]
        else:
            lr_labels = [f"LR-{i + 1}" for i in range(num_lrs)]

        x = np.arange(num_lrs)
        n_opts = len(opts_lr)
        w = 0.8 / max(1, n_opts)

        opt_colors = {
            "adamw": "#009E73",
            "muon": "#D55E00",
            "titan": "#00468B",
            "sgd": "#666666",
        }
        opt_names = {
            "adamw": "AdamW",
            "muon": "Muon",
            "titan": "TITAN",
            "sgd": "SGD",
        }

        for i, opt in enumerate(opts_lr):
            vals = lr_sweep[opt][:num_lrs]
            offset = (i - (n_opts - 1) / 2.0) * w
            col = opt_colors.get(opt.lower(), "#333333")
            name = opt_names.get(opt.lower(), opt.upper())
            delta = max(vals) - min(vals) if len(vals) > 1 else 0.0
            lbl = rf"{name} ($\Delta={delta:.1f}\%$)" if len(vals) > 1 else name
            ax2.bar(
                x + offset,
                vals,
                width=w * 0.9,
                color=col,
                alpha=0.92,
                label=lbl,
            )
        ax2.set_title("(b) Learning-Rate Robustness (ResNet-18)")
        ax2.set_xlabel(r"Base Learning Rate $\eta$")
        ax2.set_ylabel("CIFAR-10 Accuracy (%)")
        ax2.set_xticks(x)
        ax2.set_xticklabels(lr_labels)
        ax2.grid(True, ls="--", axis="y")
        ax2.legend(loc="upper center", ncol=min(3, n_opts), fontsize=7.8)
    else:
        ax2.text(
            0.5,
            0.5,
            "LR sweep recorded during training",
            ha="center",
            va="center",
            transform=ax2.transAxes,
        )

    fig_png = os.path.join(output_dir, "Fig3_NS_Depth_Tradeoff_and_LR_Sensitivity.png")
    fig_pdf = os.path.join(output_dir, "Fig3_NS_Depth_Tradeoff_and_LR_Sensitivity.pdf")
    fig.savefig(fig_png, dpi=600)
    fig.savefig(fig_pdf)
    plt.close(fig)

    # Standalone Fig. 3(a): Newton-Schulz Iteration Depth Trade-off
    fig3a, ax3a = plt.subplots(1, 1, figsize=(4.6, 3.2), dpi=600)
    fig3a.subplots_adjust(left=0.14, right=0.86, top=0.90, bottom=0.16)
    if has_k:
        ax3a_r = ax3a.twinx()
        l1a = ax3a.plot(
            avail_k,
            acc_k,
            "-o",
            color="#00468B",
            lw=2.2,
            markersize=6,
            label="Test Accuracy (%)",
        )
        l2a = ax3a_r.plot(
            avail_k,
            time_k,
            "--s",
            color="#D55E00",
            lw=1.9,
            markersize=5.5,
            label="Runtime (s/epoch)",
        )
        if 3 in avail_k:
            idx3 = avail_k.index(3)
            ax3a.axvline(3, color="#009E73", ls="-.", lw=1.2)
            ax3a.annotate(
                f"Default $K=3$\n({acc_k[idx3]:.2f}%, {time_k[idx3]:.1f}s)",
                xy=(3, acc_k[idx3]),
                xytext=(1.15, max(acc_k) - 0.22),
                fontsize=7.8,
                bbox={
                    "boxstyle": "round,pad=0.28",
                    "facecolor": "#F4F7FB",
                    "edgecolor": "#99B2CC",
                },
                arrowprops={"arrowstyle": "->", "color": "#00468B", "lw": 1.0},
            )
        ax3a.set_title(r"Trade-off Across NS Depth $K$ (CIFAR-10)")
        ax3a.set_xlabel(r"Newton-Schulz Iteration Depth $K$")
        ax3a.set_ylabel("Top-1 Accuracy (%)", color="#00468B")
        ax3a_r.set_ylabel("Runtime (s/epoch)", color="#D55E00")
        ax3a.set_xticks(avail_k)
        ax3a.grid(True, ls="--")
        lines_a = l1a + l2a
        ax3a.legend(
            lines_a, [l.get_label() for l in lines_a], loc="lower right", fontsize=7.8
        )
    else:
        ax3a.text(
            0.5,
            0.5,
            "K-depth sweep recorded during training",
            ha="center",
            va="center",
            transform=ax3a.transAxes,
        )
    fig3a.savefig(os.path.join(output_dir, "Fig3a_NS_Depth_Tradeoff.png"), dpi=600)
    fig3a.savefig(os.path.join(output_dir, "Fig3a_NS_Depth_Tradeoff.pdf"))
    plt.close(fig3a)

    # Standalone Fig. 3(b): Learning-Rate Robustness
    fig3b, ax3b = plt.subplots(1, 1, figsize=(4.6, 3.2), dpi=600)
    fig3b.subplots_adjust(left=0.14, right=0.96, top=0.90, bottom=0.16)
    if has_lr:
        for i, opt in enumerate(opts_lr):
            vals = lr_sweep[opt][:num_lrs]
            offset = (i - (n_opts - 1) / 2.0) * w
            col = opt_colors.get(opt.lower(), "#333333")
            name = opt_names.get(opt.lower(), opt.upper())
            delta = max(vals) - min(vals) if len(vals) > 1 else 0.0
            lbl = rf"{name} ($\Delta={delta:.1f}\%$)" if len(vals) > 1 else name
            ax3b.bar(
                x + offset,
                vals,
                width=w * 0.9,
                color=col,
                alpha=0.92,
                label=lbl,
            )
        ax3b.set_title("Learning-Rate Robustness (ResNet-18)")
        ax3b.set_xlabel(r"Base Learning Rate $\eta$")
        ax3b.set_ylabel("CIFAR-10 Accuracy (%)")
        ax3b.set_xticks(x)
        ax3b.set_xticklabels(lr_labels)
        ax3b.grid(True, ls="--", axis="y")
        ax3b.legend(loc="upper center", ncol=min(3, n_opts), fontsize=7.8)
    else:
        ax3b.text(
            0.5,
            0.5,
            "LR sweep recorded during training",
            ha="center",
            va="center",
            transform=ax3b.transAxes,
        )
    fig3b.savefig(os.path.join(output_dir, "Fig3b_LR_Sensitivity.png"), dpi=600)
    fig3b.savefig(os.path.join(output_dir, "Fig3b_LR_Sensitivity.pdf"))
    plt.close(fig3b)


# ====================== TRAIN / EVAL HELPER =================================
def train_and_eval(
    model, opt, tr_l, te_l, epochs, device, desc="", scheduler_type="warmup_cosine"
):
    max_lr = opt.param_groups[0].get("lr", 1e-3)
    sched, step_per_batch = build_scheduler(
        opt,
        scheduler_type=scheduler_type,
        epochs=epochs,
        steps_per_epoch=len(tr_l),
        max_lr=max_lr,
    )
    scaler = torch.amp.GradScaler(
        "cuda", init_scale=16384.0, enabled=(device.type == "cuda")
    )
    criterion = nn.CrossEntropyLoss()
    ep_secs = []
    for ep in range(epochs):
        model.train()
        t0 = time.perf_counter()
        loss_val = 0.0
        step_taken = False
        for x, y in tr_l:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scale_before = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            step_skipped = (device.type == "cuda") and (
                scaler.get_scale() < scale_before
            )
            if not step_skipped:
                step_taken = True
                if sched is not None and step_per_batch:
                    sched.step()
            loss_val = loss.item()
        if device.type == "cuda":
            torch.cuda.synchronize()
        ep_secs.append(time.perf_counter() - t0)
        if sched is not None and not step_per_batch:
            if step_taken or getattr(opt, "_opt_called", False):
                sched.step()
        print(
            f"  [{desc}] Epoch {ep + 1}/{epochs} - Loss: {loss_val:.4f} | Time: {ep_secs[-1]:.2f}s",
            flush=True,
        )

    model.eval()
    c, tot = 0, 0
    with torch.no_grad():
        for x, y in te_l:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            c += model(x).argmax(1).eq(y).sum().item()
            tot += y.size(0)
    acc = 100.0 * c / max(1, tot)
    return acc, float(np.mean(ep_secs)) if ep_secs else 0.0


# ====================== MAIN EXECUTION ======================================
def main():
    parser = argparse.ArgumentParser(
        description="TITAN Exp 3: Table IV Ablations & Fig 3 Sweeps"
    )
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--output-dir", type=str, default="./outputs_exp3")
    parser.add_argument("--epochs-c10", type=int, default=200)
    parser.add_argument("--epochs-fm", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument(
        "--scheduler",
        type=str,
        default="warmup_cosine",
        choices=["warmup_cosine", "cosine", "onecycle", "none"],
    )
    parser.add_argument("--hparams-json", type=str, default=None)
    parser.add_argument("--no-conv-mode", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--plot-only", action="store_true")
    args, _ = parser.parse_known_args()

    hparams = {}
    if args.hparams_json and os.path.exists(args.hparams_json):
        with open(args.hparams_json, encoding="utf-8") as hf:
            hparams = json.load(hf)
    conv_mode = not args.no_conv_mode
    t_cfg = hparams.get("titan", {})
    m_cfg = hparams.get("muon", {})
    a_cfg = hparams.get("adamw", {})

    os.makedirs(args.output_dir, exist_ok=True)
    out_json = os.path.join(args.output_dir, "table4_ablation_and_fig3_results.json")

    if args.plot_only:
        if os.path.exists(out_json):
            with open(out_json, encoding="utf-8") as f:
                saved = json.load(f)
            save_exp3_publication_figure(
                args.output_dir, saved.get("k_sweep", {}), saved.get("lr_sweep", {})
            )
            print(f"[Exp 3] Figure 3 regenerated from {out_json}", flush=True)
        else:
            save_exp3_publication_figure(args.output_dir, {}, {})
        return

    epochs_c10 = 20 if args.quick else args.epochs_c10
    epochs_fm = 20 if args.quick else args.epochs_fm
    runs = 1 if args.quick else args.runs
    batch_size = 64 if args.quick else args.batch_size

    device = get_safe_device()
    num_gpus = (
        torch.cuda.device_count()
        if (device.type == "cuda" and torch.cuda.is_available())
        else 0
    )
    print(
        f"[Exp 3] Device: {device} | GPUs: {num_gpus} | C10 Ep: {epochs_c10} | FM Ep: {epochs_fm}",
        flush=True,
    )

    t_lr = t_cfg.get("lr", 1e-3)
    t_wd = t_cfg.get("weight_decay", 0.01)
    t_betas = (t_cfg.get("beta1", t_cfg.get("beta", 0.9)), t_cfg.get("beta2", 0.999))
    t_eps = t_cfg.get("eps", 1e-8)
    t_ns = t_cfg.get("ns_steps", 5)

    variants = [
        (
            "TITAN (Full)",
            lambda m, lr: TITAN(
                TITAN.build_param_groups(m, weight_decay=t_wd, conv_mode=conv_mode),
                lr=lr,
                weight_decay=t_wd,
                betas=t_betas,
                eps=t_eps,
                ns_steps=t_ns,
                conv_mode=conv_mode,
            ),
        ),
        (
            "TITANAdaptive",
            lambda m, lr: TITANAdaptive(
                m.parameters(),
                lr=lr,
                weight_decay=t_wd,
                beta1=t_betas[0],
                beta2=t_betas[1],
                eps=t_eps,
                ns_steps=t_ns,
                conv_mode=conv_mode,
            ),
        ),
        (
            "- Newton-Schulz",
            lambda m, lr: TITAN(
                m.parameters(),
                lr=lr,
                weight_decay=t_wd,
                betas=t_betas,
                eps=t_eps,
                ns_steps=t_ns,
                matrix_mode=False,
                conv_mode=False,
            ),
        ),
        (
            "- Aspect Scale",
            lambda m, lr: TITAN(
                TITAN.build_param_groups(m, weight_decay=t_wd, conv_mode=conv_mode),
                lr=lr,
                weight_decay=t_wd,
                betas=t_betas,
                eps=t_eps,
                ns_steps=t_ns,
                matrix_scale=False,
                conv_mode=conv_mode,
            ),
        ),
        (
            "- Momentum",
            lambda m, lr: TITAN(
                TITAN.build_param_groups(m, weight_decay=t_wd, conv_mode=conv_mode),
                lr=lr,
                weight_decay=t_wd,
                betas=(0.0, t_betas[1]),
                eps=t_eps,
                ns_steps=t_ns,
                conv_mode=conv_mode,
            ),
        ),
        (
            "Muon Baseline",
            lambda m, lr: MuonBaseline(
                m.parameters(),
                lr=lr,
                weight_decay=m_cfg.get("weight_decay", 1e-4),
                beta=m_cfg.get("beta", 0.95),
                ns_steps=m_cfg.get("ns_steps", 5),
            ),
        ),
    ]
    if args.quick:
        variants = [variants[0], variants[1], variants[5]]

    results = {"table4_fmnist": {}, "table4_cifar10": {}, "k_sweep": {}, "lr_sweep": {}}
    if args.resume and os.path.exists(out_json):
        try:
            with open(out_json, encoding="utf-8") as f:
                loaded = json.load(f)
                if isinstance(loaded, dict):
                    results.update(loaded)
        except (json.JSONDecodeError, OSError):
            pass

    results.setdefault("table4_fmnist", {})
    results.setdefault("table4_cifar10", {})
    results.setdefault("k_sweep", {})
    results.setdefault("lr_sweep", {})

    # 1. Fashion-MNIST LeNet-5 Ablations (Table IV)
    mean_fm, std_fm = (0.2860,), (0.3530,)
    tr_fm, _, te_fm = safe_fmnist(
        args.data_dir,
        T.Compose(
            [
                T.RandomCrop(28, padding=2),
                T.RandomHorizontalFlip(),
                T.ToTensor(),
                T.Normalize(mean_fm, std_fm),
            ]
        ),
        T.Compose([T.ToTensor(), T.Normalize(mean_fm, std_fm)]),
    )
    n_fm = len(tr_fm)
    sub_n_fm = 800 if args.quick else n_fm
    tr_l_fm = make_vision_loader(
        tr_fm,
        indices=list(range(sub_n_fm)),
        batch_size=batch_size,
        mean=mean_fm,
        std=std_fm,
        shuffle=True,
        pad=2,
        hflip=True,
        device=device,
    )
    te_l_fm = make_vision_loader(
        te_fm,
        indices=list(range(min(400, len(te_fm)))) if args.quick else None,
        batch_size=batch_size,
        mean=mean_fm,
        std=std_fm,
        shuffle=False,
        device=device,
    )

    for v_name, opt_fn in variants:
        if args.resume and v_name in results.get("table4_fmnist", {}):
            print(f"[Exp 3 | Resume] Skipping Table IV FMNIST {v_name}", flush=True)
            continue
        accs, times = [], []
        for r in range(runs):
            torch.manual_seed(42 + r * 100)
            model = LeNet5(10).to(device)
            v_lr = m_cfg.get("lr", 1e-3) if "Muon" in v_name else t_lr
            acc, sec = train_and_eval(
                model,
                opt_fn(model, v_lr),
                tr_l_fm,
                te_l_fm,
                epochs_fm,
                device,
                desc=f"FMNIST {v_name}",
                scheduler_type=args.scheduler,
            )
            accs.append(acc)
            times.append(sec)
        results["table4_fmnist"][v_name] = {
            "acc_mean": float(np.mean(accs)),
            "acc_std": float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0,
            "time_s": float(np.mean(times)),
        }
        print(
            f"[Table IV FMNIST | {v_name}] Acc={np.mean(accs):.2f}% | Time={np.mean(times):.2f}s",
            flush=True,
        )
        with open(out_json, "w") as f:
            json.dump(results, f, indent=2)

    # 2. CIFAR-10 ResNet-18 Ablations (Table IV)
    mean_c, std_c = (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)
    tr_c10, _, te_c10 = safe_cifar10(
        args.data_dir,
        T.Compose(
            [
                T.RandomCrop(32, padding=4),
                T.RandomHorizontalFlip(),
                T.ToTensor(),
                T.Normalize(mean_c, std_c),
            ]
        ),
        T.Compose([T.ToTensor(), T.Normalize(mean_c, std_c)]),
        quick=args.quick,
    )
    n_c10 = len(tr_c10)
    sub_n_c10 = 128 if args.quick else n_c10
    tr_l_c10 = make_vision_loader(
        tr_c10,
        indices=list(range(sub_n_c10)),
        batch_size=batch_size,
        mean=mean_c,
        std=std_c,
        shuffle=True,
        pad=4,
        hflip=True,
        device=device,
    )
    te_l_c10 = make_vision_loader(
        te_c10,
        indices=list(range(min(64, len(te_c10)))) if args.quick else None,
        batch_size=batch_size,
        mean=mean_c,
        std=std_c,
        shuffle=False,
        device=device,
    )

    for v_name, opt_fn in variants:
        if args.resume and v_name in results.get("table4_cifar10", {}):
            print(f"[Exp 3 | Resume] Skipping Table IV CIFAR-10 {v_name}", flush=True)
            continue
        torch.manual_seed(42)
        model = ResNet18CIFAR(10).to(device)
        v_lr = m_cfg.get("lr", 1e-3) if "Muon" in v_name else t_lr
        acc, sec = train_and_eval(
            model,
            opt_fn(model, v_lr),
            tr_l_c10,
            te_l_c10,
            epochs_c10,
            device,
            desc=f"C10 {v_name}",
            scheduler_type=args.scheduler,
        )
        results["table4_cifar10"][v_name] = {"acc": acc, "time_s": sec}
        print(
            f"[Table IV CIFAR-10 | {v_name}] Acc={acc:.2f}% | Time={sec:.2f}s",
            flush=True,
        )
        with open(out_json, "w") as f:
            json.dump(results, f, indent=2)

    # 3. K-sweep (Fig 3a)
    k_list = [1, 3] if args.quick else [1, 2, 3, 4, 5, 7]
    for k in k_list:
        if args.resume and str(k) in results.get("k_sweep", {}):
            print(f"[Exp 3 | Resume] Skipping K={k}", flush=True)
            continue
        torch.manual_seed(42)
        model = ResNet18CIFAR(10).to(device)
        opt = TITAN(
            TITAN.build_param_groups(model, weight_decay=t_wd, conv_mode=conv_mode),
            lr=t_lr,
            weight_decay=t_wd,
            betas=t_betas,
            eps=t_eps,
            ns_steps=k,
            conv_mode=conv_mode,
        )
        acc, sec = train_and_eval(
            model,
            opt,
            tr_l_c10,
            te_l_c10,
            epochs_c10,
            device,
            desc=f"K={k}",
            scheduler_type=args.scheduler,
        )
        results["k_sweep"][str(k)] = {"acc": acc, "time_s": sec}
        print(f"[Fig 3a K={k}] Acc={acc:.2f}% | Time={sec:.2f}s", flush=True)
        with open(out_json, "w") as f:
            json.dump(results, f, indent=2)

    # 4. LR-sweep (Fig 3b)
    lrs = [1e-4, 3e-4, 1e-3, 3e-3]
    results["lr_values"] = lrs
    sweep_opts = ["titan", "adamw"] if args.quick else ["titan", "muon", "adamw"]
    for opt_key in sweep_opts:
        if args.resume and len(results.get("lr_sweep", {}).get(opt_key, [])) == len(lrs):
            print(f"[Exp 3 | Resume] Skipping LR sweep {opt_key}", flush=True)
            continue
        results["lr_sweep"][opt_key] = []
        for lr_val in lrs:
            torch.manual_seed(42)
            model = ResNet18CIFAR(10).to(device)
            if opt_key == "titan":
                opt = TITAN(
                    TITAN.build_param_groups(
                        model, weight_decay=t_wd, conv_mode=conv_mode
                    ),
                    lr=lr_val,
                    weight_decay=t_wd,
                    betas=t_betas,
                    eps=t_eps,
                    ns_steps=t_ns,
                    conv_mode=conv_mode,
                )
            elif opt_key == "muon":
                opt = MuonBaseline(
                    model.parameters(),
                    lr=lr_val,
                    weight_decay=m_cfg.get("weight_decay", 1e-4),
                    beta=m_cfg.get("beta", 0.95),
                    ns_steps=m_cfg.get("ns_steps", 5),
                )
            else:
                opt = torch.optim.AdamW(
                    model.parameters(),
                    lr=lr_val,
                    weight_decay=a_cfg.get("weight_decay", 1e-4),
                )
            acc, _ = train_and_eval(
                model,
                opt,
                tr_l_c10,
                te_l_c10,
                epochs_c10,
                device,
                desc=f"{opt_key} lr={lr_val}",
                scheduler_type=args.scheduler,
            )
            results["lr_sweep"][opt_key].append(acc)
            print(
                f"[Fig 3b LR Sweep | {opt_key.upper()} | lr={lr_val}] Acc={acc:.2f}%",
                flush=True,
            )
        with open(out_json, "w") as f:
            json.dump(results, f, indent=2)

    save_exp3_publication_figure(
        args.output_dir, results["k_sweep"], results["lr_sweep"]
    )
    print(f"\n[Exp 3 Complete] Results saved to {out_json}", flush=True)


if __name__ == "__main__":
    main()
