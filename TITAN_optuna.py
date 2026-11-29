"""
TITAN Optimizer Hyperparameter Optimization (CIFAR-10 & Fashion-MNIST)
======================================================================
Kaggle-ready script using Optuna (TPE Sampler + Median Pruner) to find the
optimal learning rate and hyperparameters (`lr`, `weight_decay`, `beta`,
`ns_steps`, `eps`, `batch_size`, and LR schedule) for the TITAN optimizer on
both Fashion-MNIST and CIFAR-10, followed by full retraining, test evaluation,
and diagnostic plotting.

Compatible with:
- Kaggle Notebooks (paste directly into a cell; safely ignores Jupyter CLI flags)
- Command-line execution (`python titan_optuna_kaggle.py --trials 25 --search-epochs 10`)
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import time
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as T

from fast_vision import make_vision_loader
from titan_optimizer import TITAN, newton_schulz_orthogonalize

try:
    import optuna
    from optuna.pruners import MedianPruner
    from optuna.samplers import TPESampler
except ImportError:
    optuna = None
    MedianPruner = None
    TPESampler = None


# ====================== BASELINE & HPO HELPERS ===============================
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


def suggest_optimizer_params(trial: optuna.Trial, opt_name: str) -> Dict:
    """Equal-budget hyperparameter search spaces for TITAN and all baselines."""
    common = {
        "batch_size": trial.suggest_categorical("batch_size", [64, 128, 256]),
        "scheduler": trial.suggest_categorical(
            "scheduler", ["warmup_cosine", "cosine", "onecycle", "none"]
        ),
        "label_smoothing": trial.suggest_float("label_smoothing", 0.0, 0.1),
    }
    k = opt_name.lower()
    if k == "titan":
        common.update(
            {
                "lr": trial.suggest_float("lr", 2e-4, 3e-2, log=True),
                "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
                "beta": trial.suggest_float("beta", 0.80, 0.98),
                "ns_steps": trial.suggest_int("ns_steps", 2, 5),
                "eps": trial.suggest_categorical("eps", [1e-8, 1e-7, 1e-6]),
            }
        )
    elif k == "muon":
        common.update(
            {
                "lr": trial.suggest_float("lr", 2e-4, 3e-2, log=True),
                "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
                "beta": trial.suggest_float("beta", 0.80, 0.98),
                "ns_steps": trial.suggest_int("ns_steps", 2, 5),
            }
        )
    elif k in ("adamw", "adam"):
        common.update(
            {
                "lr": trial.suggest_float("lr", 1e-4, 1e-2, log=True),
                "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
                "beta1": trial.suggest_float("beta1", 0.85, 0.95),
            }
        )
    elif k == "sgd":
        common.update(
            {
                "lr": trial.suggest_float("lr", 5e-3, 3e-1, log=True),
                "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
                "momentum": trial.suggest_float("momentum", 0.80, 0.95),
            }
        )
    else:
        raise ValueError(f"Unsupported optimizer for tuning: {opt_name}")
    return common


def create_tuned_optimizer(
    opt_name: str, model: nn.Module, params_dict: Dict, conv_mode: bool = True
) -> Optimizer:
    k = opt_name.lower()
    if k == "titan":
        wd = params_dict["weight_decay"]
        groups = TITAN.build_param_groups(model, weight_decay=wd, conv_mode=conv_mode)
        return TITAN(
            groups,
            lr=params_dict["lr"],
            weight_decay=wd,
            betas=(params_dict["beta"], 0.999),
            eps=params_dict["eps"],
            ns_steps=params_dict["ns_steps"],
            conv_mode=conv_mode,
        )
    if k == "muon":
        return MuonBaseline(
            model.parameters(),
            lr=params_dict["lr"],
            weight_decay=params_dict["weight_decay"],
            beta=params_dict["beta"],
            ns_steps=params_dict["ns_steps"],
        )
    if k == "adamw":
        return torch.optim.AdamW(
            model.parameters(),
            lr=params_dict["lr"],
            weight_decay=params_dict["weight_decay"],
            betas=(params_dict["beta1"], 0.999),
        )
    if k == "adam":
        return torch.optim.Adam(
            model.parameters(),
            lr=params_dict["lr"],
            weight_decay=params_dict["weight_decay"],
            betas=(params_dict["beta1"], 0.999),
        )
    if k == "sgd":
        return torch.optim.SGD(
            model.parameters(),
            lr=params_dict["lr"],
            momentum=params_dict["momentum"],
            weight_decay=params_dict["weight_decay"],
        )
    raise ValueError(f"Unsupported optimizer: {opt_name}")


# ====================== REPRODUCIBILITY & UTILITIES =========================
def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True


def get_default_dirs() -> Tuple[str, str]:
    """Detect Kaggle environment paths automatically."""
    if os.path.exists("/kaggle/working"):
        data_dir = "/kaggle/working/data"
        out_dir = "/kaggle/working/titan_optuna_results"
    else:
        data_dir = "./data"
        out_dir = "./titan_optuna_results"
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)
    return data_dir, out_dir


# ====================== MODEL ARCHITECTURES =================================
def conv_bn_act(in_c: int, out_c: int, pool: bool = False) -> nn.Sequential:
    layers = [
        nn.Conv2d(in_c, out_c, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_c),
        nn.GELU(),
    ]
    if pool:
        layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers)


class ResNet9(nn.Module):
    """
    Fast, high-accuracy ResNet-9 architecture tailored for 28x28 (FMNIST)
    and 32x32 (CIFAR-10) images. Ideal for rapid hyperparameter sweeps.
    """

    def __init__(
        self, in_channels: int = 3, num_classes: int = 10, dropout: float = 0.1
    ):
        super().__init__()
        self.conv1 = conv_bn_act(in_channels, 64)
        self.conv2 = conv_bn_act(64, 128, pool=True)
        self.res1 = nn.Sequential(conv_bn_act(128, 128), conv_bn_act(128, 128))

        self.conv3 = conv_bn_act(128, 256, pool=True)
        self.conv4 = conv_bn_act(256, 512, pool=True)
        self.res2 = nn.Sequential(conv_bn_act(512, 512), conv_bn_act(512, 512))

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(x)
        out = self.conv2(out)
        out = self.res1(out) + out
        out = self.conv3(out)
        out = self.conv4(out)
        out = self.res2(out) + out
        return self.classifier(out)


def build_model(dataset_name: str, arch: str = "resnet9") -> nn.Module:
    in_channels = 1 if dataset_name.lower() == "fmnist" else 3
    if arch.lower() == "resnet18":
        model = torchvision.models.resnet18(weights=None, num_classes=10)
        # Adapt stem for small 28x28 / 32x32 images so spatial resolution is preserved
        model.conv1 = nn.Conv2d(
            in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False
        )
        model.maxpool = nn.Identity()
        return model
    return ResNet9(in_channels=in_channels, num_classes=10)


# ====================== DATASET & DATALOADERS ===============================
def load_datasets(dataset_name: str, data_dir: str, smoke_test: bool = False):
    name = dataset_name.lower()
    if smoke_test:
        img_size = (1, 28, 28) if name == "fmnist" else (3, 32, 32)
        train_ds = torchvision.datasets.FakeData(
            size=256, image_size=img_size, num_classes=10, transform=T.ToTensor()
        )
        test_ds = torchvision.datasets.FakeData(
            size=64, image_size=img_size, num_classes=10, transform=T.ToTensor()
        )
        return train_ds, test_ds

    if name == "fmnist":
        mean, std = (0.2860,), (0.3530,)
        train_tf = T.Compose(
            [
                T.RandomCrop(28, padding=3),
                T.RandomHorizontalFlip(),
                T.ToTensor(),
                T.Normalize(mean, std),
            ]
        )
        test_tf = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
        train_ds = torchvision.datasets.FashionMNIST(
            root=data_dir, train=True, download=True, transform=train_tf
        )
        test_ds = torchvision.datasets.FashionMNIST(
            root=data_dir, train=False, download=True, transform=test_tf
        )
    elif name == "cifar10":
        mean, std = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)
        train_tf = T.Compose(
            [
                T.RandomCrop(32, padding=4),
                T.RandomHorizontalFlip(),
                T.ToTensor(),
                T.Normalize(mean, std),
            ]
        )
        test_tf = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
        train_ds = torchvision.datasets.CIFAR10(
            root=data_dir, train=True, download=True, transform=train_tf
        )
        test_ds = torchvision.datasets.CIFAR10(
            root=data_dir, train=False, download=True, transform=test_tf
        )
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    return train_ds, test_ds


def create_search_loaders(
    train_ds,
    batch_size: int,
    subset_fraction: float = 1.0,
    val_split: float = 0.1,
    num_workers: int = 2,
    seed: int = 42,
    dataset_name: str = "cifar10",
    device: torch.device | None = None,
) -> Tuple[DataLoader, DataLoader]:
    """
    Create train and validation splits from the training set so the official
    test set remains strictly unseen during Optuna hyperparameter tuning.
    """
    n_total = len(train_ds)
    rng = np.random.default_rng(seed)
    indices = rng.permutation(n_total)

    if 0.0 < subset_fraction < 1.0:
        n_keep = max(128, int(n_total * subset_fraction))
        indices = indices[:n_keep]

    n_val = max(64, int(len(indices) * val_split))
    val_idx = indices[:n_val].tolist()
    train_idx = indices[n_val:].tolist()

    # Use deterministic normalization-only transforms on the validation split
    val_base_ds = copy.copy(train_ds)
    if hasattr(train_ds, "transform") and hasattr(train_ds.transform, "transforms"):
        norm_transforms = [
            t
            for t in train_ds.transform.transforms
            if isinstance(t, (T.ToTensor, T.Normalize))
        ]
        if norm_transforms:
            val_base_ds.transform = T.Compose(norm_transforms)

    if dataset_name.lower() == "fmnist":
        mean, std, pad = (0.2860,), (0.3530,), 3
    else:
        mean, std, pad = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616), 4

    train_loader = make_vision_loader(
        train_ds,
        indices=train_idx,
        batch_size=batch_size,
        mean=mean,
        std=std,
        shuffle=True,
        pad=pad,
        hflip=True,
        device=device,
        num_workers=num_workers,
    )
    val_loader = make_vision_loader(
        val_base_ds,
        indices=val_idx,
        batch_size=batch_size * 2,
        mean=mean,
        std=std,
        shuffle=False,
        device=device,
        num_workers=num_workers,
    )
    return train_loader, val_loader


# ====================== TRAINING & EVALUATION LOOPS =========================
def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: TITAN,
    criterion: nn.Module,
    device: torch.device,
    scaler: torch.amp.GradScaler,
    scheduler=None,
    step_scheduler_per_batch: bool = False,
    use_amp: bool = True,
) -> Tuple[float, float]:
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    amp_enabled = use_amp and (device.type == "cuda")

    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            outputs = model(inputs)
            loss = criterion(outputs, targets)

        if not torch.isfinite(loss):
            return float("nan"), 0.0

        scaler.scale(loss).backward()
        scale_before = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()

        # Only advance per-batch scheduler if GradScaler did not skip optimizer.step()
        step_skipped = amp_enabled and (scaler.get_scale() < scale_before)
        if scheduler is not None and step_scheduler_per_batch and not step_skipped:
            scheduler.step()

        batch_sz = targets.size(0)
        running_loss += loss.item() * batch_sz
        preds = outputs.argmax(dim=1)
        correct += (preds == targets).sum().item()
        total += batch_sz

    avg_loss = running_loss / max(1, total)
    accuracy = 100.0 * correct / max(1, total)
    return avg_loss, accuracy


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool = True,
) -> Tuple[float, float]:
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    amp_enabled = use_amp and (device.type == "cuda")

    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            outputs = model(inputs)
            loss = criterion(outputs, targets)

        batch_sz = targets.size(0)
        running_loss += loss.item() * batch_sz
        preds = outputs.argmax(dim=1)
        correct += (preds == targets).sum().item()
        total += batch_sz

    avg_loss = running_loss / max(1, total)
    accuracy = 100.0 * correct / max(1, total)
    return avg_loss, accuracy


def build_scheduler(
    optimizer: Optimizer,
    scheduler_type: str,
    epochs: int,
    steps_per_epoch: int,
    max_lr: float,
):
    if scheduler_type == "warmup_cosine":
        warmup_ep = min(5, max(1, epochs // 5))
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
    elif scheduler_type == "onecycle":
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


# ====================== OPTUNA OBJECTIVE & STUDY ============================
def run_optuna_study_for_dataset(
    dataset_name: str,
    data_dir: str,
    out_dir: str,
    device: torch.device,
    optimizer_name: str = "titan",
    arch: str = "resnet9",
    n_trials: int = 20,
    search_epochs: int = 10,
    final_epochs: int = 25,
    subset_fraction: float = 1.0,
    num_workers: int = 2,
    use_amp: bool = True,
    conv_mode: bool = True,
    seed: int = 42,
    smoke_test: bool = False,
) -> Dict:
    if optuna is None or TPESampler is None or MedianPruner is None:
        raise ImportError("Optuna is required to run TITAN_optuna.py (`pip install optuna`).")
    print(f"\n{'=' * 74}")
    print(
        f"Starting {optimizer_name.upper()} Hyperparameter Optimization for {dataset_name.upper()}"
    )
    print(
        f"Device: {device} | Arch: {arch} | Trials: {n_trials} | "
        f"Search Epochs: {search_epochs} | AMP: {use_amp and device.type == 'cuda'}"
    )
    print(f"{'=' * 74}")

    train_ds, test_ds = load_datasets(dataset_name, data_dir, smoke_test=smoke_test)
    amp_enabled = use_amp and (device.type == "cuda")

    def objective(trial: optuna.Trial) -> float:
        set_seed(seed + trial.number)
        cfg = suggest_optimizer_params(trial, optimizer_name)

        train_loader, val_loader = create_search_loaders(
            train_ds,
            batch_size=cfg["batch_size"],
            subset_fraction=subset_fraction,
            val_split=0.1,
            num_workers=num_workers,
            seed=seed,
            dataset_name=dataset_name,
            device=device,
        )

        model = build_model(dataset_name, arch=arch).to(device)
        optimizer = create_tuned_optimizer(
            optimizer_name, model, cfg, conv_mode=conv_mode
        )
        scheduler, step_per_batch = build_scheduler(
            optimizer, cfg["scheduler"], search_epochs, len(train_loader), cfg["lr"]
        )
        criterion = nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])
        scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

        best_val_acc = 0.0
        for epoch in range(search_epochs):
            train_loss, _ = train_one_epoch(
                model,
                train_loader,
                optimizer,
                criterion,
                device,
                scaler=scaler,
                scheduler=scheduler,
                step_scheduler_per_batch=step_per_batch,
                use_amp=use_amp,
            )
            if math.isnan(train_loss):
                raise optuna.TrialPruned("NaN training loss encountered.")

            if scheduler is not None and not step_per_batch:
                scheduler.step()

            _, val_acc = evaluate(model, val_loader, criterion, device, use_amp=use_amp)
            best_val_acc = max(best_val_acc, val_acc)

            trial.report(val_acc, step=epoch)
            if trial.should_prune():
                print(
                    f"  [{optimizer_name.upper()} Trial {trial.number + 1:02d}/{n_trials:02d}] "
                    f"Pruned at epoch {epoch + 1}/{search_epochs} (Val Acc: {val_acc:.2f}%)"
                )
                raise optuna.TrialPruned()

        print(
            f"  [{optimizer_name.upper()} Trial {trial.number + 1:02d}/{n_trials:02d}] "
            f"Best Val Acc: {best_val_acc:.2f}% | lr={cfg['lr']:.5f}, wd={cfg['weight_decay']:.2e}, "
            f"bs={cfg['batch_size']}, sched={cfg['scheduler']}"
        )
        return best_val_acc

    sampler = TPESampler(seed=seed, multivariate=True)
    pruner = MedianPruner(
        n_startup_trials=max(3, n_trials // 4),
        n_warmup_steps=max(2, search_epochs // 3),
    )

    study = optuna.create_study(
        study_name=f"{optimizer_name.lower()}_{dataset_name.lower()}",
        direction="maximize",
        sampler=sampler,
        pruner=pruner,
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_params = study.best_params
    print(
        f"\n[{dataset_name.upper()} | {optimizer_name.upper()}] Best Validation Accuracy: {study.best_value:.2f}%"
    )
    print(f"[{dataset_name.upper()} | {optimizer_name.upper()}] Best Hyperparameters:")
    for k, v in best_params.items():
        print(f"  - {k}: {v}")

    # Save Optuna trials history to CSV if pandas is installed
    try:
        trials_df = study.trials_dataframe()
        csv_path = os.path.join(
            out_dir, f"optuna_trials_{optimizer_name.lower()}_{dataset_name.lower()}.csv"
        )
        trials_df.to_csv(csv_path, index=False)
        print(f"[{dataset_name.upper()}] Saved trial history to {csv_path}")
    except Exception as exc:
        print(f"[{dataset_name.upper()}] Skipped CSV export: {exc}")

    # ---- Final Retraining on Full Training Dataset & Test Set Evaluation ----
    print(
        f"\n[{dataset_name.upper()} | {optimizer_name.upper()}] Training final model for {final_epochs} epochs..."
    )
    set_seed(seed)
    if dataset_name.lower() == "fmnist":
        mean_f, std_f, pad_f = (0.2860,), (0.3530,), 3
    else:
        mean_f, std_f, pad_f = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616), 4
    full_train_loader = make_vision_loader(
        train_ds,
        batch_size=best_params["batch_size"],
        mean=mean_f,
        std=std_f,
        shuffle=True,
        pad=pad_f,
        hflip=True,
        device=device,
        num_workers=num_workers,
    )
    test_loader = make_vision_loader(
        test_ds,
        batch_size=best_params["batch_size"] * 2,
        mean=mean_f,
        std=std_f,
        shuffle=False,
        device=device,
        num_workers=num_workers,
    )

    final_model = build_model(dataset_name, arch=arch).to(device)
    final_optimizer = create_tuned_optimizer(
        optimizer_name, final_model, best_params, conv_mode=conv_mode
    )
    final_scheduler, step_per_batch = build_scheduler(
        final_optimizer,
        best_params["scheduler"],
        final_epochs,
        len(full_train_loader),
        best_params["lr"],
    )
    final_criterion = nn.CrossEntropyLoss(
        label_smoothing=best_params["label_smoothing"]
    )
    eval_criterion = nn.CrossEntropyLoss()
    final_scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    best_test_acc = 0.0
    history = []

    for epoch in range(1, final_epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = train_one_epoch(
            final_model,
            full_train_loader,
            final_optimizer,
            final_criterion,
            device,
            scaler=final_scaler,
            scheduler=final_scheduler,
            step_scheduler_per_batch=step_per_batch,
            use_amp=use_amp,
        )
        if final_scheduler is not None and not step_per_batch:
            final_scheduler.step()

        te_loss, te_acc = evaluate(
            final_model, test_loader, eval_criterion, device, use_amp=use_amp
        )
        elapsed = time.time() - t0

        if te_acc > best_test_acc:
            best_test_acc = te_acc
            ckpt_path = os.path.join(
                out_dir,
                f"{optimizer_name.lower()}_best_{dataset_name.lower()}_model.pt",
            )
            torch.save(
                {
                    "optimizer": optimizer_name.lower(),
                    "dataset": dataset_name,
                    "arch": arch,
                    "best_params": best_params,
                    "test_accuracy": best_test_acc,
                    "model_state_dict": final_model.state_dict(),
                },
                ckpt_path,
            )

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(tr_loss, 4),
                "train_acc": round(tr_acc, 2),
                "test_loss": round(te_loss, 4),
                "test_acc": round(te_acc, 2),
            }
        )
        print(
            f"  [{optimizer_name.upper()}] Epoch {epoch:02d}/{final_epochs:02d} ({elapsed:.1f}s) | "
            f"Train Loss: {tr_loss:.4f} ({tr_acc:.2f}%) | "
            f"Test Acc: {te_acc:.2f}% (Best: {best_test_acc:.2f}%)"
        )

    return {
        "optimizer": optimizer_name.lower(),
        "dataset": dataset_name,
        "best_validation_accuracy": round(float(study.best_value), 2),
        "best_test_accuracy": round(float(best_test_acc), 2),
        "best_hyperparameters": best_params,
        "training_history": history,
    }


def save_training_plots(summary_results: Dict, out_dir: str) -> None:
    """Save accuracy and loss curves for each dataset/optimizer study."""
    try:
        import matplotlib.pyplot as plt

        n_ds = len(summary_results)
        if n_ds == 0:
            return
        fig, axes = plt.subplots(n_ds, 2, figsize=(12, 4.5 * n_ds), squeeze=False)
        for idx, (study_key, info) in enumerate(summary_results.items()):
            hist = info["training_history"]
            epochs = [h["epoch"] for h in hist]
            tr_acc = [h["train_acc"] for h in hist]
            te_acc = [h["test_acc"] for h in hist]
            tr_loss = [h["train_loss"] for h in hist]
            te_loss = [h["test_loss"] for h in hist]

            ax_acc = axes[idx, 0]
            ax_acc.plot(epochs, tr_acc, label="Train Accuracy (%)", linewidth=2)
            ax_acc.plot(epochs, te_acc, label="Test Accuracy (%)", linewidth=2)
            ax_acc.set_title(
                f"{study_key.upper()} Accuracy (Best Test: {info['best_test_accuracy']:.2f}%)"
            )
            ax_acc.set_xlabel("Epoch")
            ax_acc.set_ylabel("Accuracy (%)")
            ax_acc.grid(True, alpha=0.3)
            ax_acc.legend()

            ax_loss = axes[idx, 1]
            ax_loss.plot(epochs, tr_loss, label="Train Loss", linewidth=2)
            ax_loss.plot(epochs, te_loss, label="Test Loss", linewidth=2)
            ax_loss.set_title(f"{study_key.upper()} Loss Trajectory")
            ax_loss.set_xlabel("Epoch")
            ax_loss.set_ylabel("Cross-Entropy Loss")
            ax_loss.grid(True, alpha=0.3)
            ax_loss.legend()

        plt.tight_layout()
        plot_path = os.path.join(out_dir, "optuna_training_curves.png")
        plt.savefig(plot_path, dpi=150)
        plt.close(fig)
        print(f"Saved training plots to: {plot_path}")
    except Exception as exc:
        print(f"Plot generation skipped: {exc}")


# ====================== MAIN ENTRYPOINT =====================================
def parse_args():
    default_data_dir, default_out_dir = get_default_dirs()
    parser = argparse.ArgumentParser(
        description="Equal-Budget Optuna HPO for TITAN and Baseline Optimizers"
    )
    parser.add_argument(
        "--optimizers",
        nargs="+",
        default=["titan", "muon", "adamw", "adam", "sgd"],
        choices=["titan", "muon", "adamw", "adam", "sgd"],
        help="Optimizers to tune with identical trial budget and scheduler family.",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["fmnist", "cifar10"],
        choices=["fmnist", "cifar10"],
        help="Datasets to optimize on (default: both fmnist and cifar10).",
    )
    parser.add_argument(
        "--arch",
        type=str,
        default="resnet9",
        choices=["resnet9", "resnet18"],
        help="Model architecture (resnet9 is fast and high-accuracy).",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=20,
        help="Number of Optuna trials per optimizer/dataset (default: 20).",
    )
    parser.add_argument(
        "--search-epochs",
        type=int,
        default=10,
        help="Number of training epochs per Optuna trial (default: 10).",
    )
    parser.add_argument(
        "--final-epochs",
        type=int,
        default=25,
        help="Number of epochs for final retraining with best hyperparameters.",
    )
    parser.add_argument(
        "--subset-fraction",
        type=float,
        default=1.0,
        help="Fraction of training data used during Optuna search (e.g., 0.5 for faster sweeps).",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=2,
        help="DataLoader worker processes (2 is recommended on Kaggle).",
    )
    parser.add_argument(
        "--no-amp",
        action="store_true",
        help="Disable automatic mixed precision (AMP) on CUDA.",
    )
    parser.add_argument(
        "--no-conv-mode",
        action="store_true",
        help="Disable conv_mode=True for TITAN on CNN search architectures.",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for reproducibility."
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=default_data_dir,
        help="Dataset cache directory.",
    )
    parser.add_argument(
        "--out-dir", type=str, default=default_out_dir, help="Output results directory."
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a quick synthetic offline test to verify all code paths.",
    )
    # Use parse_known_args so Jupyter/Kaggle kernel '-f' flags never trigger errors
    args, _ = parser.parse_known_args()
    return args


def main():
    args = parse_args()
    if optuna is None:
        raise ImportError("Optuna is required to run TITAN_optuna.py (`pip install optuna`).")
    set_seed(args.seed)
    os.makedirs(args.data_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    summary_results = {}
    hparams_by_dataset: Dict[str, Dict] = {}
    for ds_name in args.datasets:
        hparams_by_dataset[ds_name] = {}
        for opt_name in args.optimizers:
            res = run_optuna_study_for_dataset(
                dataset_name=ds_name,
                data_dir=args.data_dir,
                out_dir=args.out_dir,
                device=device,
                optimizer_name=opt_name,
                arch=args.arch,
                n_trials=args.trials,
                search_epochs=args.search_epochs,
                final_epochs=args.final_epochs,
                subset_fraction=args.subset_fraction,
                num_workers=args.num_workers,
                use_amp=not args.no_amp,
                conv_mode=not args.no_conv_mode,
                seed=args.seed,
                smoke_test=args.smoke_test,
            )
            summary_results[f"{ds_name}_{opt_name}"] = res
            hparams_by_dataset[ds_name][opt_name] = res["best_hyperparameters"]

        ds_hparams_path = os.path.join(args.out_dir, f"hparams_{ds_name}.json")
        with open(ds_hparams_path, "w", encoding="utf-8") as hf:
            json.dump(hparams_by_dataset[ds_name], hf, indent=2)
        print(f"Exported benchmark-ready hyperparameters to: {ds_hparams_path}")

    summary_path = os.path.join(args.out_dir, "optuna_best_hyperparameters.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_results, f, indent=2)

    save_training_plots(summary_results, args.out_dir)

    print(f"\n{'=' * 74}")
    print("FINAL SUMMARY: EQUAL-BUDGET BEST HYPERPARAMETERS & TEST ACCURACY")
    print(f"{'=' * 74}")
    for key, info in summary_results.items():
        print(f"\n* {key.upper()}:")
        print(f"  - Best Validation Accuracy : {info['best_validation_accuracy']:.2f}%")
        print(f"  - Best Test Accuracy       : {info['best_test_accuracy']:.2f}%")
        for hk, hv in info["best_hyperparameters"].items():
            print(f"  - {hk:<24s} : {hv}")
    print(f"\nSaved full summary JSON to: {summary_path}")


if __name__ == "__main__":
    main()
