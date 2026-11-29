"""
exp5_cross_arch_wrn_vit_wikitext2.py
====================================
STANDALONE SCRIPT 5 (Kaggle 2xT4 GPU / Local Execution)
Paper: TITAN Optimizer (IEEE TPAMI)
Authors: Furqan Yaqub Khan and Tawseef Ayoub Shaikh, Member, IEEE

Executes:
  1. Wide ResNet-28-10 (WRN-28-10) on Fashion-MNIST across AdamW, Muon, and TITAN.
  2. Vision Transformer (ViT-Small/4 for CIFAR-10, width 256, depth 6, patch 4) across AdamW, Muon, and TITAN.
  3. 6-Layer Autoregressive Causal Transformer LM on real WikiText-2 (train + validation splits).
  4. Fig. 4(b) Cross-Architecture Generalization & Fig. 5 WikiText-2 Validation Perplexity (600 DPI PNG + Vector PDF).
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import os
import time
import urllib.request

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from torch import nn
from torch.optim.optimizer import Optimizer
from torch.utils.data import DataLoader, TensorDataset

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


# ====================== WIKITEXT-2 REAL DATASET LOADER ======================
_WIKITEXT2_URLS = {
    "train.txt": "https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/train.txt",
    "valid.txt": "https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/valid.txt",
    "test.txt": "https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/test.txt",
}


def _ensure_wikitext2_files(data_dir: str) -> tuple[str, str]:
    wt_dir = os.path.join(data_dir, "wikitext-2")
    os.makedirs(wt_dir, exist_ok=True)
    train_path = os.path.join(wt_dir, "train.txt")
    valid_path = os.path.join(wt_dir, "valid.txt")

    if os.path.exists(train_path) and os.path.exists(valid_path):
        return train_path, valid_path

    # Check standard raw token filenames if user placed Merity archive files locally.
    alt_train = os.path.join(wt_dir, "wiki.train.tokens")
    alt_valid = os.path.join(wt_dir, "wiki.valid.tokens")
    if os.path.exists(alt_train) and os.path.exists(alt_valid):
        return alt_train, alt_valid

    # Try HuggingFace datasets if installed, otherwise download official WikiText-2 text files.
    try:
        from datasets import load_dataset  # type: ignore

        ds = load_dataset("wikitext", "wikitext-2-raw-v1")
        with open(train_path, "w", encoding="utf-8") as f:
            f.write("\n".join(ds["train"]["text"]))
        with open(valid_path, "w", encoding="utf-8") as f:
            f.write("\n".join(ds["validation"]["text"]))
        return train_path, valid_path
    except Exception:
        pass

    for fname, url in _WIKITEXT2_URLS.items():
        dst = os.path.join(wt_dir, fname)
        if not os.path.exists(dst):
            try:
                urllib.request.urlretrieve(url, dst)
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to download WikiText-2 ({fname}) from {url}: {exc}. "
                    f"Place train.txt and valid.txt in {wt_dir} or install `datasets`."
                ) from exc

    return train_path, valid_path


def _tokenize_file(path: str) -> list[str]:
    tokens: list[str] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            words = line.strip().split()
            if words:
                tokens.extend(words)
                tokens.append("<eos>")
    return tokens


def load_wikitext2_splits(
    data_dir: str,
    seq_len: int = 64,
    max_vocab: int = 10000,
    batch_size: int = 128,
    quick: bool = False,
) -> tuple[DataLoader, DataLoader, int]:
    """Load real WikiText-2 train and validation splits with train-only vocabulary."""
    train_path, valid_path = _ensure_wikitext2_files(data_dir)
    train_words = _tokenize_file(train_path)
    valid_words = _tokenize_file(valid_path)

    counts = Counter(train_words)
    vocab = ["<unk>"] + [
        tok for tok, _ in counts.most_common(max(1, max_vocab - 1)) if tok != "<unk>"
    ]
    stoi = {tok: idx for idx, tok in enumerate(vocab)}
    unk_id = stoi["<unk>"]

    def _to_blocks(words: list[str], max_blocks: int | None = None) -> TensorDataset:
        ids = [stoi.get(w, unk_id) for w in words]
        n_blocks = len(ids) // seq_len
        if max_blocks is not None:
            n_blocks = min(n_blocks, max_blocks)
        if n_blocks < 1:
            raise RuntimeError(f"Insufficient tokens ({len(ids)}) for seq_len={seq_len}.")
        arr = np.asarray(ids[: n_blocks * seq_len], dtype=np.int64).reshape(
            n_blocks, seq_len
        )
        return TensorDataset(
            torch.from_numpy(arr[:, :-1]).long(),
            torch.from_numpy(arr[:, 1:]).long(),
        )

    tr_ds = _to_blocks(train_words, max_blocks=256 if quick else None)
    va_ds = _to_blocks(valid_words, max_blocks=64 if quick else None)
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    va_loader = DataLoader(va_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    return tr_loader, va_loader, len(vocab)


# ====================== OPTIMIZERS ==========================================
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


def make_exp5_optimizer(
    opt_name: str,
    model: nn.Module,
    conv_mode: bool = False,
    hparams: dict | None = None,
):
    k = opt_name.lower()
    cfg = (hparams or {}).get(k, {})
    if k == "titan":
        wd = cfg.get("weight_decay", 0.01)
        groups = TITAN.build_param_groups(
            model, weight_decay=wd, conv_mode=conv_mode
        )
        return TITAN(
            groups,
            lr=cfg.get("lr", 1e-3),
            weight_decay=wd,
            betas=(cfg.get("beta1", cfg.get("beta", 0.9)), cfg.get("beta2", 0.999)),
            eps=cfg.get("eps", 1e-8),
            ns_steps=cfg.get("ns_steps", 5),
            conv_mode=conv_mode,
        )
    if k == "muon":
        return MuonBaseline(
            model.parameters(),
            lr=cfg.get("lr", 1e-3),
            weight_decay=cfg.get("weight_decay", 1e-4),
            beta=cfg.get("beta", 0.95),
            ns_steps=cfg.get("ns_steps", 5),
        )
    return torch.optim.AdamW(
        model.parameters(),
        lr=cfg.get("lr", 1e-3),
        weight_decay=cfg.get("weight_decay", 1e-4),
    )


# ====================== BACKBONE ARCHITECTURES ==============================
class WideBasicBlock(nn.Module):
    def __init__(self, in_p, p, s=1, drop=0.3):
        super().__init__()
        self.b1 = nn.BatchNorm2d(in_p)
        self.c1 = nn.Conv2d(in_p, p, 3, stride=s, padding=1, bias=False)
        self.drop = nn.Dropout(drop)
        self.b2 = nn.BatchNorm2d(p)
        self.c2 = nn.Conv2d(p, p, 3, stride=1, padding=1, bias=False)
        self.sc = nn.Sequential()
        if s != 1 or in_p != p:
            self.sc = nn.Sequential(nn.Conv2d(in_p, p, 1, stride=s, bias=False))

    def forward(self, x):
        out = self.drop(self.c1(F.relu(self.b1(x), inplace=True)))
        out = self.c2(F.relu(self.b2(out), inplace=True))
        return out + self.sc(x)


class WRN28_10(nn.Module):
    def __init__(self, num_classes=10, in_channels=1, widen_factor=10, drop_rate=0.3):
        super().__init__()
        k = widen_factor
        n = 4
        self.conv1 = nn.Conv2d(in_channels, 16, 3, padding=1, bias=False)
        self.l1 = self._wide_layer(16, 16 * k, n, 1, drop_rate)
        self.l2 = self._wide_layer(16 * k, 32 * k, n, 2, drop_rate)
        self.l3 = self._wide_layer(32 * k, 64 * k, n, 2, drop_rate)
        self.bn1 = nn.BatchNorm2d(64 * k)
        self.fc = nn.Linear(64 * k, num_classes)

    def _wide_layer(self, in_p, p, num_blocks, s, drop):
        strides = [s] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(WideBasicBlock(in_p, p, stride, drop))
            in_p = p
        return nn.Sequential(*layers)

    def forward(self, x):
        out = self.conv1(x)
        out = self.l1(out)
        out = self.l2(out)
        out = self.l3(out)
        out = F.relu(self.bn1(out), inplace=True)
        out = F.adaptive_avg_pool2d(out, (1, 1)).flatten(1)
        return self.fc(out)


class ViTCIFAR(nn.Module):
    def __init__(
        self,
        img_size=32,
        patch_size=4,
        num_classes=10,
        dim=256,
        depth=6,
        heads=8,
        mlp_dim=512,
    ):
        super().__init__()
        num_patches = (img_size // patch_size) ** 2
        patch_dim = 3 * patch_size * patch_size
        self.patch_size = patch_size
        self.to_patch = nn.Linear(patch_dim, dim)
        self.pos_emb = nn.Parameter(torch.randn(1, num_patches + 1, dim) * 0.02)
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=heads,
            dim_feedforward=mlp_dim,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=depth)
        self.mlp_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, num_classes))

    def forward(self, img):
        p = self.patch_size
        b, c, h, w = img.shape
        x = (
            img.reshape(b, c, h // p, p, w // p, p)
            .permute(0, 2, 4, 1, 3, 5)
            .flatten(3)
            .flatten(1, 2)
        )
        x = self.to_patch(x)
        cls = self.cls_token.expand(b, -1, -1)
        x = torch.cat((cls, x), dim=1) + self.pos_emb
        x = self.enc(x)
        return self.mlp_head(x[:, 0])


class TransformerLM(nn.Module):
    def __init__(
        self, vocab_size=1000, dim=128, depth=6, heads=4, mlp_dim=512, max_seq_len=64
    ):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, dim)
        self.pos = nn.Embedding(max_seq_len, dim)
        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=heads,
            dim_feedforward=mlp_dim,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=depth)
        self.ln = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab_size, bias=False)
        nn.init.normal_(self.tok.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.pos.weight, mean=0.0, std=0.02)
        self.head.weight = self.tok.weight

    def forward(self, idx):
        _b, t = idx.shape
        pos = torch.arange(0, t, dtype=torch.long, device=idx.device).unsqueeze(0)
        x = self.tok(idx) + self.pos(pos)
        mask = nn.Transformer.generate_square_subsequent_mask(t, device=idx.device)
        return self.head(self.ln(self.blocks(x, mask=mask, is_causal=True)))


# ====================== PUBLICATION FIGURE 4(b) =============================
def save_exp5_publication_figure(
    output_dir: str,
    res: dict | None = None,
    r18_acc: dict | None = None,
    r50_acc: dict | None = None,
):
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
    fig, ax = plt.subplots(1, 1, figsize=(4.6, 3.2), dpi=600)
    fig.subplots_adjust(left=0.14, right=0.96, top=0.88, bottom=0.20)

    # Extract strictly real measured outcomes (zero hardcoded numbers)
    r18_dict = {}
    if r18_acc:
        for k in ["adamw", "muon", "titan"]:
            if k in r18_acc and r18_acc[k] is not None:
                r18_dict[k] = float(r18_acc[k])

    r50_dict = {}
    if r50_acc:
        for k in ["adamw", "muon", "titan"]:
            if k in r50_acc and r50_acc[k] is not None:
                r50_dict[k] = float(r50_acc[k])

    wrn_dict = {}
    if res and "wrn28_10_fmnist" in res and isinstance(res["wrn28_10_fmnist"], dict):
        for k in ["adamw", "muon", "titan"]:
            if k in res["wrn28_10_fmnist"] and res["wrn28_10_fmnist"][k] is not None:
                wrn_dict[k] = float(res["wrn28_10_fmnist"][k])

    vit_dict = {}
    vit_section = res.get("vit_cifar10", res.get("vit_b16_cifar10", {})) if res else {}
    if isinstance(vit_section, dict):
        for k in ["adamw", "muon", "titan"]:
            if k in vit_section and vit_section[k] is not None:
                vit_dict[k] = float(vit_section[k])

    candidate_benchmarks = [
        ("ResNet-18\n(C-10)", r18_dict),
        ("ResNet-50\n(C-10)", r50_dict),
        ("WRN-28-10\n(FMNIST)", wrn_dict),
        ("ViT-Small/4\n(C-10)", vit_dict),
    ]
    active_benchmarks = [(name, d) for name, d in candidate_benchmarks if len(d) > 0]

    w = 0.25
    target_opts = [
        ("adamw", "AdamW", "#009E73", -w),
        ("muon", "Muon", "#D55E00", 0.0),
        ("titan", "TITAN ", "#00468B", w),
    ]

    if active_benchmarks:
        arch_names = [b[0] for b in active_benchmarks]
        x_idx = np.arange(len(arch_names))
        all_vals = [
            b[1][k]
            for b in active_benchmarks
            for k, _, _, _ in target_opts
            if k in b[1]
        ]

        for opt_key, opt_label, opt_col, offset in target_opts:
            bar_heights = [b[1].get(opt_key, np.nan) for b in active_benchmarks]
            ax.bar(x_idx + offset, bar_heights, width=w, color=opt_col, label=opt_label)

        ax.set_title("(b) Cross-Architecture Generalization")
        ax.set_xlabel("Backbone Architecture & Benchmark", labelpad=5)
        ax.set_ylabel("Top-1 Accuracy (%)")
        ax.set_xticks(x_idx)
        ax.set_xticklabels(arch_names)
        if all_vals:
            ax.set_ylim(max(0.0, min(all_vals) - 2.5), min(100.0, max(all_vals) + 2.5))
        ax.grid(True, ls="--", axis="y")
        ax.legend(loc="upper left", ncol=3, fontsize=7.8)
    else:
        ax.text(
            0.5,
            0.5,
            "Cross-Architecture Generalization\n(Awaiting real experimental run results from Exp 1, 4, 5)",
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontsize=8.5,
        )
        ax.set_title("(b) Cross-Architecture Generalization")
        ax.set_xticks([])
        ax.set_yticks([])

    fig_png = os.path.join(output_dir, "Fig4b_Cross_Architecture_Generalization.png")
    fig_pdf = os.path.join(output_dir, "Fig4b_Cross_Architecture_Generalization.pdf")
    fig.savefig(fig_png, dpi=600)
    fig.savefig(fig_pdf)
    plt.close(fig)


# ====================== PUBLICATION FIGURE 5: WIKITEXT-2 PERPLEXITY =========
def save_exp5_ppl_figure(output_dir: str, ppl_curves: dict):
    """Fig. 5 — WikiText-2 causal-LM validation perplexity convergence curves."""
    if not ppl_curves or not any(len(v) > 0 for v in ppl_curves.values()):
        return  # nothing to plot yet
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
    fig, ax = plt.subplots(1, 1, figsize=(4.6, 3.0), dpi=600)
    fig.subplots_adjust(left=0.14, right=0.96, top=0.88, bottom=0.18)

    colors = {"titan": "#00468B", "muon": "#D55E00", "adamw": "#009E73"}
    styles = {"titan": "-", "muon": "-", "adamw": "-."}
    lwidths = {"titan": 2.3, "muon": 1.5, "adamw": 1.5}

    for opt_name, ppl_list in ppl_curves.items():
        if not ppl_list:
            continue
        epochs_ax = np.arange(1, len(ppl_list) + 1)
        ax.plot(
            epochs_ax,
            ppl_list,
            styles.get(opt_name, "-"),
            color=colors.get(opt_name, "#333333"),
            lw=lwidths.get(opt_name, 1.5),
            label=f"{opt_name.upper()} (final PPL={ppl_list[-1]:.1f})",
        )

    ax.set_title("WikiText-2 Causal-LM Validation Perplexity")
    ax.set_xlabel("Training Epoch")
    ax.set_ylabel("Perplexity")
    ax.grid(True, ls="--")
    ax.legend(loc="upper right", fontsize=7.8)

    fig_png = os.path.join(output_dir, "Fig5_WikiText2_Perplexity_Convergence.png")
    fig_pdf = os.path.join(output_dir, "Fig5_WikiText2_Perplexity_Convergence.pdf")
    fig.savefig(fig_png, dpi=600)
    fig.savefig(fig_pdf)
    plt.close(fig)
    print(f"[Exp 5] Fig 5 saved -> {fig_png}", flush=True)


# ====================== MAIN EXECUTION ======================================
def main():
    parser = argparse.ArgumentParser(
        description="TITAN Exp 5: Cross-Architecture Generalization & WikiText-2"
    )
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--output-dir", type=str, default="./outputs_exp5")
    parser.add_argument("--epochs-wrn", type=int, default=65)
    parser.add_argument("--epochs-vit", type=int, default=90)
    parser.add_argument("--epochs-lm", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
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

    os.makedirs(args.output_dir, exist_ok=True)
    out_json = os.path.join(args.output_dir, "cross_arch_and_wikitext2_results.json")

    base_dir = os.path.dirname(args.output_dir)
    exp1_file = os.path.join(
        base_dir, "outputs_exp1", "table1_cifar10_resnet18_results.json"
    )
    exp4_file = os.path.join(
        base_dir, "outputs_exp4", "table3_resnet50_pareto_results.json"
    )
    r18_acc, r50_acc = {}, {}
    if os.path.exists(exp1_file):
        try:
            with open(exp1_file, encoding="utf-8") as f:
                d = json.load(f)
            table1 = d.get("table1", {})
            for k in ["adamw", "muon", "titan"]:
                vals = [
                    seed_dict[k]["acc_mean"]
                    for seed_dict in table1.values()
                    if isinstance(seed_dict, dict)
                    and k in seed_dict
                    and "acc_mean" in seed_dict[k]
                ]
                if vals:
                    r18_acc[k] = float(np.mean(vals))
        except (json.JSONDecodeError, OSError):
            pass

    if os.path.exists(exp4_file):
        try:
            with open(exp4_file, encoding="utf-8") as f:
                d = json.load(f)
            for k in ["adamw", "muon", "titan"]:
                if k in d and isinstance(d[k], dict) and "acc" in d[k]:
                    r50_acc[k] = float(d[k]["acc"])
        except (json.JSONDecodeError, OSError):
            pass

    if args.plot_only:
        if os.path.exists(out_json):
            with open(out_json, encoding="utf-8") as f:
                saved = json.load(f)
            save_exp5_publication_figure(args.output_dir, saved, r18_acc, r50_acc)
            save_exp5_ppl_figure(args.output_dir, saved.get("wikitext2_ppl_curves", {}))
            print(f"[Exp 5] Figure 4b + Fig 5 regenerated from {out_json}", flush=True)
        else:
            save_exp5_publication_figure(args.output_dir, {}, r18_acc, r50_acc)
        return

    ep_wrn = 20 if args.quick else args.epochs_wrn
    ep_vit = 20 if args.quick else args.epochs_vit
    ep_lm = 20 if args.quick else args.epochs_lm
    opts = ["titan", "adamw"] if args.quick else ["titan", "muon", "adamw"]
    batch_size = 64 if args.quick else args.batch_size

    device = get_safe_device()
    num_gpus = (
        torch.cuda.device_count()
        if (device.type == "cuda" and torch.cuda.is_available())
        else 0
    )
    print(
        f"[Exp 5] Device: {device} | GPUs: {num_gpus} | WRN Ep: {ep_wrn} | ViT Ep: {ep_vit} | LM Ep: {ep_lm}",
        flush=True,
    )

    results = {
        "wrn28_10_fmnist": {},
        "vit_cifar10": {},
        "wikitext2_val_perplexity": {},
        "wikitext2_ppl_curves": {},
    }
    if args.resume and os.path.exists(out_json):
        try:
            with open(out_json, encoding="utf-8") as f:
                loaded = json.load(f)
                if isinstance(loaded, dict):
                    results.update(loaded)
        except (json.JSONDecodeError, OSError):
            pass

    results.setdefault("wrn28_10_fmnist", {})
    results.setdefault("vit_cifar10", {})
    results.setdefault("wikitext2_val_perplexity", {})
    results.setdefault("wikitext2_ppl_curves", {})

    # 1. WRN-28-10 on Fashion-MNIST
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
    sub_fm = 800 if args.quick else len(tr_fm)
    tr_l_fm = make_vision_loader(
        tr_fm,
        indices=list(range(sub_fm)),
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

    for opt_name in opts:
        if args.resume and opt_name in results.get("wrn28_10_fmnist", {}):
            print(f"[Exp 5 | Resume] Skipping WRN {opt_name}", flush=True)
            continue
        torch.manual_seed(42)
        w_factor = 2 if args.quick else 10
        model = WRN28_10(10, 1, widen_factor=w_factor).to(device)
        if num_gpus > 1:
            model = nn.DataParallel(model, device_ids=list(range(num_gpus)))
        opt = make_exp5_optimizer(
            opt_name, model, conv_mode=conv_mode, hparams=hparams
        )
        sched, step_per_batch = build_scheduler(
            opt,
            scheduler_type=args.scheduler,
            epochs=ep_wrn,
            steps_per_epoch=len(tr_l_fm),
            max_lr=opt.param_groups[0]["lr"],
        )
        scaler = torch.amp.GradScaler(
            "cuda", init_scale=16384.0, enabled=(device.type == "cuda")
        )
        criterion = nn.CrossEntropyLoss()

        for ep in range(ep_wrn):
            model.train()
            t0 = time.perf_counter()
            step_taken = False
            for x, y in tr_l_fm:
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
            if sched is not None and not step_per_batch:
                if step_taken or getattr(opt, "_opt_called", False):
                    sched.step()
            print(
                f"  [WRN-28-10 | {opt_name.upper()}] Epoch {ep + 1}/{ep_wrn} - Loss: {loss.item():.4f} | Time: {time.perf_counter() - t0:.2f}s",
                flush=True,
            )

        model.eval()
        c, tot = 0, 0
        with torch.no_grad():
            for x, y in te_l_fm:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                c += model(x).argmax(1).eq(y).sum().item()
                tot += y.size(0)
        acc = 100.0 * c / max(1, tot)
        results.setdefault("wrn28_10_fmnist", {})[opt_name] = float(acc)
        print(f"[WRN-28-10 FMNIST | {opt_name.upper()}] Acc={acc:.2f}%", flush=True)
        with open(out_json, "w") as f:
            json.dump(results, f, indent=2)

    # 2. ViT-Small/4 (width 256, depth 6, patch 4) on CIFAR-10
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
    sub_c10 = 800 if args.quick else len(tr_c10)
    tr_l_c10 = make_vision_loader(
        tr_c10,
        indices=list(range(sub_c10)),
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
        indices=list(range(min(400, len(te_c10)))) if args.quick else None,
        batch_size=batch_size,
        mean=mean_c,
        std=std_c,
        shuffle=False,
        device=device,
    )

    for opt_name in opts:
        if args.resume and opt_name in results.get("vit_cifar10", {}):
            print(f"[Exp 5 | Resume] Skipping ViT {opt_name}", flush=True)
            continue
        torch.manual_seed(42)
        v_depth = 2 if args.quick else 6
        model = ViTCIFAR(32, 4, 10, dim=256, depth=v_depth, heads=8).to(device)
        if num_gpus > 1:
            model = nn.DataParallel(model, device_ids=list(range(num_gpus)))
        opt = make_exp5_optimizer(opt_name, model, conv_mode=False, hparams=hparams)
        sched, step_per_batch = build_scheduler(
            opt,
            scheduler_type=args.scheduler,
            epochs=ep_vit,
            steps_per_epoch=len(tr_l_c10),
            max_lr=opt.param_groups[0]["lr"],
        )
        scaler = torch.amp.GradScaler(
            "cuda", init_scale=16384.0, enabled=(device.type == "cuda")
        )
        criterion = nn.CrossEntropyLoss()

        for ep in range(ep_vit):
            model.train()
            t0 = time.perf_counter()
            step_taken = False
            for x, y in tr_l_c10:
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
            if sched is not None and not step_per_batch:
                if step_taken or getattr(opt, "_opt_called", False):
                    sched.step()
            print(
                f"  [ViT-Small/4 | {opt_name.upper()}] Epoch {ep + 1}/{ep_vit} - Loss: {loss.item():.4f} | Time: {time.perf_counter() - t0:.2f}s",
                flush=True,
            )

        model.eval()
        c, tot = 0, 0
        with torch.no_grad():
            for x, y in te_l_c10:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                c += model(x).argmax(1).eq(y).sum().item()
                tot += y.size(0)
        acc = 100.0 * c / max(1, tot)
        results.setdefault("vit_cifar10", {})[opt_name] = float(acc)
        print(f"[ViT-Small/4 CIFAR-10 | {opt_name.upper()}] Acc={acc:.2f}%", flush=True)
        with open(out_json, "w") as f:
            json.dump(results, f, indent=2)

    # 3. 6-layer Causal Transformer LM on real WikiText-2 (train + validation splits)
    seq_len = 64
    lm_tr, lm_val, vocab_size = load_wikitext2_splits(
        args.data_dir,
        seq_len=seq_len,
        max_vocab=10000,
        batch_size=batch_size,
        quick=args.quick,
    )

    for opt_name in opts:
        if args.resume and opt_name in results.get("wikitext2_val_perplexity", {}):
            print(f"[Exp 5 | Resume] Skipping WikiText-2 {opt_name}", flush=True)
            continue
        torch.manual_seed(42)
        lm_depth = 2 if args.quick else 6
        model = TransformerLM(
            vocab_size=vocab_size, dim=128, depth=lm_depth, heads=4, max_seq_len=seq_len
        ).to(device)
        opt = make_exp5_optimizer(opt_name, model, conv_mode=False, hparams=hparams)
        sched, step_per_batch = build_scheduler(
            opt,
            scheduler_type=args.scheduler,
            epochs=ep_lm,
            steps_per_epoch=len(lm_tr),
            max_lr=opt.param_groups[0]["lr"],
        )
        scaler = torch.amp.GradScaler(
            "cuda", init_scale=16384.0, enabled=(device.type == "cuda")
        )
        criterion = nn.CrossEntropyLoss()

        ppl_curve: list[float] = []
        val_loss = 0.0
        for ep in range(ep_lm):
            model.train()
            t0 = time.perf_counter()
            step_taken = False
            for x, y in lm_tr:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    logits = model(x)
                    loss = criterion(logits.reshape(-1, vocab_size), y.reshape(-1))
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
            if sched is not None and not step_per_batch:
                if step_taken or getattr(opt, "_opt_called", False):
                    sched.step()

            # Held-out WikiText-2 validation perplexity evaluation
            model.eval()
            val_loss_sum, val_tokens = 0.0, 0
            with torch.no_grad():
                for x, y in lm_val:
                    x, y = (
                        x.to(device, non_blocking=True),
                        y.to(device, non_blocking=True),
                    )
                    with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                        logits = model(x)
                        v_loss = criterion(
                            logits.reshape(-1, vocab_size), y.reshape(-1)
                        )
                    n_tok = y.numel()
                    val_loss_sum += v_loss.item() * n_tok
                    val_tokens += n_tok
            val_loss = val_loss_sum / max(1, val_tokens)
            ep_ppl = float(math.exp(min(val_loss, 20.0)))
            ppl_curve.append(ep_ppl)
            print(
                f"  [Transformer LM (depth={lm_depth}) | {opt_name.upper()}] Epoch {ep + 1}/{ep_lm}"
                f" - Val Loss: {val_loss:.4f}  Val PPL: {ep_ppl:.2f}"
                f" | Time: {time.perf_counter() - t0:.2f}s",
                flush=True,
            )

        final_ppl = ppl_curve[-1] if ppl_curve else float(math.exp(min(val_loss, 20.0)))
        results.setdefault("wikitext2_val_perplexity", {})[opt_name] = final_ppl
        results.setdefault("wikitext2_ppl_curves", {})[opt_name] = ppl_curve
        print(
            f"[Transformer LM WikiText-2 | {opt_name.upper()}] Final Val Perplexity={final_ppl:.2f}",
            flush=True,
        )
        with open(out_json, "w") as f:
            json.dump(results, f, indent=2)

    save_exp5_publication_figure(args.output_dir, results, r18_acc, r50_acc)
    save_exp5_ppl_figure(args.output_dir, results.get("wikitext2_ppl_curves", {}))
    print(f"\n[Exp 5 Complete] Results saved to {out_json}", flush=True)


if __name__ == "__main__":
    main()
