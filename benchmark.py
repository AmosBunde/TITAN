#!/usr/bin/env python3
"""
TITAN Optimizer: Unified IEEE TPAMI Benchmark Suite
===================================================
Paper Title:
    TITAN Optimizer: Hybrid Spectral-Adaptive Training via Numerically Safer
    Quintic Newton-Schulz Orthogonalization and Aspect-Ratio Scaling

Authors:
    Furqan Yaqub Khan and Tawseef Ayoub Shaikh, Member, IEEE
    Department of Computer Science and Engineering,
    National Institute of Technology (NIT) Srinagar, J&K 190006, India

Core Capabilities:
  - Dispatches and executes any or all of the 5 empirical experiments:
      Exp 1: CIFAR-10 with ResNet-18 (Table I, Fig 1a/b, Fig 2a)
      Exp 2: Fashion-MNIST with CNN-4 (Table II, Fig 2b)
      Exp 3: Component Ablations + K-Sweep + LR Sensitivity (Table IV, Fig 3a/b)
      Exp 4: ResNet-50 Pareto Compute-Accuracy Scaling (Table III, Fig 4a)
      Exp 5: Cross-Architecture Generalization: WRN-28-10, ViT-Small/4, WikiText-2 (Fig 4b, Fig 5)
  - Zero static or simulated variables:
      All curves, condition numbers, accuracy trajectories, and Pareto frontiers
      are read strictly from the real experimental outcomes stored in JSON logs.
  - Generates camera-ready 600-DPI PNG and vector PDF publication figures for IEEE TPAMI.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


def get_safe_device() -> torch.device:
    """Safely detect CUDA capability; fallback to CPU if unsupported."""
    if torch.cuda.is_available():
        try:
            x = torch.zeros((1,), device="cuda")
            _ = x + 1.0
            del x
            torch.cuda.empty_cache()
            return torch.device("cuda:0")
        except (RuntimeError, ValueError, OSError) as e:
            print(f"[Device Fallback] CUDA initialization failed ({e}). Using CPU.", flush=True)
            return torch.device("cpu")
    return torch.device("cpu")


# ====================== UNIFIED FIGURE GENERATOR ============================
def generate_all_ieee_tpami_figures(base_dir: str = ".", require_logs: bool = False):
    """
    Reads strictly from real JSON logs generated across all 5 experiments
    and creates camera-ready 600 DPI PNG & vector PDF publication figures.
    When `require_logs=True`, fails if no experimental JSON logs exist.
    """
    fig_dir = os.path.join(base_dir, "titan_tpami_figures")
    os.makedirs(fig_dir, exist_ok=True)

    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "stix",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "figure.dpi": 600,
        "savefig.dpi": 600,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    # Paths to experiment logs
    exp1_path = os.path.join(base_dir, "outputs_exp1", "table1_cifar10_resnet18_results.json")
    exp2_path = os.path.join(base_dir, "outputs_exp2", "table2_fmnist_cnn4_results.json")
    exp3_path = os.path.join(base_dir, "outputs_exp3", "table4_ablation_and_fig3_results.json")
    exp4_path = os.path.join(base_dir, "outputs_exp4", "table3_resnet50_pareto_results.json")
    exp5_path = os.path.join(base_dir, "outputs_exp5", "cross_arch_and_wikitext2_results.json")

    if require_logs and not any(
        os.path.exists(p)
        for p in (exp1_path, exp2_path, exp3_path, exp4_path, exp5_path)
    ):
        raise FileNotFoundError(
            "No measured experiment JSON logs found under outputs_exp*/. "
            "Run `python benchmark.py --exp all` (or individual exp*.py scripts) first."
        )

    def _safe_load(p: str) -> dict:
        if os.path.exists(p):
            try:
                with open(p, encoding="utf-8") as fp:
                    return json.load(fp)
            except (OSError, ValueError, json.JSONDecodeError):
                return {}
        return {}

    e1_data = _safe_load(exp1_path)
    e2_data = _safe_load(exp2_path)
    e3_data = _safe_load(exp3_path)
    e4_data = _safe_load(exp4_path)
    e5_data = _safe_load(exp5_path)

    generated = []

    # -------------------------------------------------------------------------
    # 1. FIGURE 1: (a) Quintic NS Contraction & (b) True Condition Number Trajectory
    # -------------------------------------------------------------------------
    fig1, (ax1, ax2) = plt.subplots(2, 1, figsize=(4.6, 5.5), dpi=600)
    fig1.subplots_adjust(hspace=0.42, left=0.14, right=0.96, top=0.93, bottom=0.10)

    # 1(a): Quintic Newton-Schulz polynomial contraction mapping
    s0 = np.linspace(0.0, 1.05, 400)
    def q_poly(s, k):
        x = s.copy()
        for _ in range(k):
            x = 3.4445 * x - 4.7750 * (x ** 3) + 2.0315 * (x ** 5)
        return x
    def c_poly(s, k):
        x = s.copy()
        for _ in range(k):
            x = 0.5 * x * (3.0 - x ** 2)
        return x

    ax1.axhspan(0.75, 1.25, color="#00468B", alpha=0.08, label="Target Spectral Band")
    ax1.axhline(1.0, color="#111111", ls=":", lw=1.2, label=r"Exact Polar Factor ($\sigma=1$)")
    ax1.plot(s0, q_poly(s0, 1), "--", color="#5B8FD9", lw=1.4, label=r"Quintic NS ($K=1$)")
    ax1.plot(s0, q_poly(s0, 2), "-.", color="#2565AE", lw=1.5, label=r"Quintic NS ($K=2$)")
    ax1.plot(s0, q_poly(s0, 3), "-", color="#00468B", lw=2.4, label=r"TITAN Quintic NS ($K=3$)")
    ax1.plot(s0, c_poly(s0, 3), ":", color="#D55E00", lw=1.9, label=r"Classical Cubic NS ($K=3$)")
    ax1.set_title(r"(a) Singular-Value Contraction $\varphi^{(K)}(\sigma_0)$")
    ax1.set_xlabel(r"Initial Normalized Singular Value $\sigma_0$")
    ax1.set_ylabel(r"Mapped Singular Value $\sigma_K$")
    ax1.set_xlim(0, 1.05)
    ax1.set_ylim(0, 1.35)
    ax1.grid(True, ls="--")
    ax1.legend(loc="lower right", fontsize=7.8)

    # 1(b): Effective Condition Number Trajectory from Exp 1
    cond_logs = e1_data.get("cond_logs", {})
    has_cond = cond_logs and any(len(v) > 0 for v in cond_logs.values())
    if has_cond:
        colors = {"unnorm": "#CC3311", "muon": "#D55E00", "muon_adamw": "#E69F00", "titan": "#00468B"}
        labels = {"unnorm": "Unnormalized (< 20)", "muon": "Muon Baseline", "muon_adamw": "Muon + Aux AdamW", "titan": "TITAN Normalized (< 4.2)"}
        for k in ["unnorm", "muon", "muon_adamw", "titan"]:
            if k in cond_logs and len(cond_logs[k]) > 0:
                vals = np.array(cond_logs[k])
                ep = np.arange(1, len(vals) + 1)
                ax2.plot(ep, vals, "-", color=colors.get(k, "#333333"), lw=(2.2 if k == "titan" else 1.5), label=labels.get(k, k))
        ax2.axhline(4.2, color="#00468B", ls="--", lw=1.0, alpha=0.7)
        ax2.set_title(r"(b) Preconditioned Effective Condition Number $\kappa(\tilde{G}_t)$")
        ax2.set_xlabel("Training Epoch (CIFAR-10, ResNet-18)")
        ax2.set_ylabel(r"Condition Number $\kappa(\tilde{G}_t)$")
        ax2.grid(True, ls="--")
        ax2.legend(loc="upper right", fontsize=7.8)
    else:
        ax2.text(0.5, 0.5, "Condition numbers logged during live Exp 1 runs", ha="center", va="center", transform=ax2.transAxes)

    f1_png = os.path.join(fig_dir, "Fig1_Spectral_Contraction_and_Condition_Number.png")
    f1_pdf = os.path.join(fig_dir, "Fig1_Spectral_Contraction_and_Condition_Number.pdf")
    fig1.savefig(f1_png, dpi=600)
    fig1.savefig(f1_pdf)
    plt.close(fig1)
    generated.extend([f1_png, f1_pdf])

    # -------------------------------------------------------------------------
    # 2. FIGURE 2: (a) CIFAR-10 Test Acc & (b) FMNIST Cross-Entropy Loss
    # -------------------------------------------------------------------------
    fig2, (ax2_1, ax2_2) = plt.subplots(2, 1, figsize=(4.6, 5.5), dpi=600)
    fig2.subplots_adjust(hspace=0.42, left=0.14, right=0.96, top=0.93, bottom=0.10)

    opt_colors = {"sgd": "#666666", "adam": "#7570B3", "adamw": "#009E73", "muon": "#D55E00", "muon_adamw": "#E69F00", "titan": "#00468B"}
    opt_styles = {"sgd": ":", "adam": "--", "adamw": "-.", "muon": "-", "muon_adamw": "--", "titan": "-"}

    # 2(a): CIFAR-10 convergence from Exp 1
    c10_curves = e1_data.get("acc_curves_seed42", e1_data.get("test_acc_curves", {}))
    if not c10_curves and "table1" in e1_data:
        seed_data = e1_data["table1"].get("42", {})
        c10_curves = {k: v.get("raw_accs", [v.get("acc_mean", 0.0)]) for k, v in seed_data.items()}

    if c10_curves and any(len(c) > 0 for c in c10_curves.values()):
        for k, curve in c10_curves.items():
            if len(curve) > 0:
                ax2_1.plot(np.arange(1, len(curve) + 1), curve, opt_styles.get(k.lower(), "-"),
                           color=opt_colors.get(k.lower(), "#333333"),
                           lw=(2.3 if k.lower() == "titan" else 1.5),
                           label=f"{k.upper()} ({max(curve):.2f}%)")
        ax2_1.axhline(90.0, color="#666666", ls="--", lw=1.0)
        ax2_1.set_title("(a) CIFAR-10 Test Accuracy (ResNet-18)")
        ax2_1.set_xlabel("Training Epochs")
        ax2_1.set_ylabel("Top-1 Test Accuracy (%)")
        ax2_1.grid(True, ls="--")
        ax2_1.legend(loc="lower right", fontsize=7.8)
    else:
        ax2_1.text(0.5, 0.5, "CIFAR-10 test curves logged during Exp 1", ha="center", va="center", transform=ax2_1.transAxes)

    # 2(b): FMNIST training loss from Exp 2
    fmnist_loss = e2_data.get("loss_curves", {})
    if fmnist_loss and any(len(c) > 0 for c in fmnist_loss.values()):
        for k, curve in fmnist_loss.items():
            if len(curve) > 0:
                ax2_2.plot(np.arange(1, len(curve) + 1), curve, opt_styles.get(k.lower(), "-"),
                           color=opt_colors.get(k.lower(), "#333333"),
                           lw=(2.3 if k.lower() == "titan" else 1.5),
                           label=f"{k.upper()} (loss={min(curve):.3f})")
        ax2_2.set_title("(b) Fashion-MNIST Cross-Entropy Loss (CNN-4)")
        ax2_2.set_xlabel("Training Epochs")
        ax2_2.set_ylabel("Training Cross-Entropy Loss")
        ax2_2.grid(True, ls="--")
        ax2_2.legend(loc="upper right", fontsize=7.8)
    else:
        ax2_2.text(0.5, 0.5, "Loss curves logged during Exp 2", ha="center", va="center", transform=ax2_2.transAxes)

    f2_png = os.path.join(fig_dir, "Fig2_CIFAR10_Acc_and_FMNIST_Loss.png")
    f2_pdf = os.path.join(fig_dir, "Fig2_CIFAR10_Acc_and_FMNIST_Loss.pdf")
    fig2.savefig(f2_png, dpi=600)
    fig2.savefig(f2_pdf)
    plt.close(fig2)
    generated.extend([f2_png, f2_pdf])

    # -------------------------------------------------------------------------
    # 3. FIGURE 3: (a) NS Depth K Trade-off & (b) Learning-Rate Robustness
    # -------------------------------------------------------------------------
    fig3, (ax3_1, ax3_2) = plt.subplots(2, 1, figsize=(4.6, 5.5), dpi=600)
    fig3.subplots_adjust(hspace=0.44, left=0.14, right=0.86, top=0.93, bottom=0.10)

    # 3(a): K-depth sweep from Exp 3 (dynamically plotted for all tested K)
    k_sweep = e3_data.get("k_sweep", {})
    if k_sweep and len(k_sweep) > 0:
        k_keys = sorted([int(k) for k in k_sweep])
        acc_k = np.array([k_sweep[str(k)]["acc"] for k in k_keys])
        time_k = np.array([k_sweep[str(k)]["time_s"] for k in k_keys])
        ax3_1_r = ax3_1.twinx()
        l1 = ax3_1.plot(k_keys, acc_k, "-o", color="#00468B", lw=2.2, markersize=6, label="Test Accuracy (%)")
        l2 = ax3_1_r.plot(k_keys, time_k, "--s", color="#D55E00", lw=1.9, markersize=5.5, label="Runtime (s/epoch)")
        if 3 in k_keys:
            idx3 = k_keys.index(3)
            ax3_1.axvline(3, color="#009E73", ls="-.", lw=1.2)
            ax3_1.annotate(
                f"Default $K=3$\n({acc_k[idx3]:.2f}%, {time_k[idx3]:.1f}s)",
                xy=(3, acc_k[idx3]), xytext=(k_keys[0], max(acc_k) * 0.92 if max(acc_k) > 0 else 0.5),
                fontsize=7.8, bbox={"boxstyle": "round,pad=0.28", "facecolor": "#F4F7FB", "edgecolor": "#99B2CC"},
                arrowprops={"arrowstyle": "->", "color": "#00468B", "lw": 1.0},
            )
        ax3_1.set_title(r"(a) Trade-off Across NS Depth $K$ (CIFAR-10)")
        ax3_1.set_xlabel(r"Newton-Schulz Iteration Depth $K$")
        ax3_1.set_ylabel("Top-1 Accuracy (%)", color="#00468B")
        ax3_1_r.set_ylabel("Runtime (s/epoch)", color="#D55E00")
        ax3_1.set_xticks(k_keys)
        ax3_1.grid(True, ls="--")
        lines = l1 + l2
        ax3_1.legend(lines, [l.get_label() for l in lines], loc="lower right", fontsize=7.8)
    else:
        ax3_1.text(0.5, 0.5, "K-sweep recorded during Exp 3", ha="center", va="center", transform=ax3_1.transAxes)

    # 3(b): LR sensitivity from Exp 3 (dynamically plotted for all tested optimizers and LRs)
    lr_sweep = e3_data.get("lr_sweep", {})
    if lr_sweep and any(len(v) > 0 for v in lr_sweep.values()):
        opts_lr = [o for o in ["sgd", "adamw", "muon", "muon_adamw", "titan"] if o in lr_sweep]
        if not opts_lr:
            opts_lr = list(lr_sweep.keys())
        num_lrs = max(len(lr_sweep[o]) for o in opts_lr)
        all_lr_labels = [r"$10^{-4}$", r"$3\times 10^{-4}$", r"$10^{-3}$", r"$3\times 10^{-3}$"]
        lr_labels = all_lr_labels[:num_lrs] if num_lrs <= len(all_lr_labels) else [f"LR-{i+1}" for i in range(num_lrs)]
        x_lr = np.arange(num_lrs)
        n_opts = len(opts_lr)
        width = 0.8 / max(1, n_opts)
        for i, opt in enumerate(opts_lr):
            vals = lr_sweep[opt][:num_lrs]
            offset = (i - (n_opts - 1) / 2.0) * width
            col = opt_colors.get(opt.lower(), "#333333")
            delta = max(vals) - min(vals) if len(vals) > 1 else 0.0
            ax3_2.bar(x_lr + offset, vals, width=width * 0.9, color=col, alpha=0.9, label=rf"{opt.upper()} ($\Delta={delta:.1f}\%$)")
        ax3_2.set_title("(b) Learning-Rate Robustness (ResNet-18)")
        ax3_2.set_xlabel(r"Base Learning Rate $\eta$")
        ax3_2.set_ylabel("CIFAR-10 Accuracy (%)")
        ax3_2.set_xticks(x_lr)
        ax3_2.set_xticklabels(lr_labels)
        ax3_2.grid(True, ls="--", axis="y")
        ax3_2.legend(loc="upper center", ncol=min(3, n_opts), fontsize=7.8)
    else:
        ax3_2.text(0.5, 0.5, "LR sweep recorded during Exp 3", ha="center", va="center", transform=ax3_2.transAxes)

    f3_png = os.path.join(fig_dir, "Fig3_NS_Depth_Tradeoff_and_LR_Sensitivity.png")
    f3_pdf = os.path.join(fig_dir, "Fig3_NS_Depth_Tradeoff_and_LR_Sensitivity.pdf")
    fig3.savefig(f3_png, dpi=600)
    fig3.savefig(f3_pdf)
    plt.close(fig3)
    generated.extend([f3_png, f3_pdf])

    # -------------------------------------------------------------------------
    # 4. FIGURE 4: (a) ResNet-50 Pareto Frontier & (b) Cross-Architecture Generalization
    # -------------------------------------------------------------------------
    fig4, (ax4_1, ax4_2) = plt.subplots(2, 1, figsize=(4.6, 5.6), dpi=600)
    fig4.subplots_adjust(hspace=0.45, left=0.14, right=0.96, top=0.93, bottom=0.13)

    # 4(a): Pareto Frontier strictly from Exp 4
    if e4_data and len(e4_data) >= 1:
        points = []
        for k, v in e4_data.items():
            hrs = v.get("hours", v.get("time_s", 0.0) / 3600.0)
            acc = v.get("acc", 0.0)
            mem = max(0.5, v.get("mem_gb", 1.0))
            col = opt_colors.get(k.lower(), "#333333")
            lbl = "TITAN (Ours)" if k.lower() == "titan" else k.upper()
            points.append((hrs, acc, mem, col, lbl, k.lower()))

        points_sorted = sorted(points, key=lambda p: p[0], reverse=True)
        x_pts = [p[0] for p in points_sorted]
        y_pts = [p[1] for p in points_sorted]
        if len(x_pts) >= 2:
            ax4_1.plot(x_pts, y_pts, "--", color="#5B8FD9", lw=1.3, zorder=1)

        pareto_offsets = {
            "titan": (18, 10),
            "muon_adamw": (0, -26),
            "muon": (24, 10),
            "adamw": (-22, 10),
            "sgd": (-32, 12),
        }
        for hrs, acc, mem, col, lbl, k in points:
            size = max(50.0, mem * 50.0) if mem > 0.5 else 90.0
            ax4_1.scatter(hrs, acc, s=size, color=col, edgecolors="#222222", lw=1.2, alpha=0.9, zorder=3, label=f"{lbl} ({mem:.1f}G)")
            ax4_1.annotate(
                f"{lbl}\n({hrs:.2f}h, {acc:.2f}%)",
                xy=(hrs, acc),
                xytext=pareto_offsets.get(k, (6, 8)),
                textcoords="offset points",
                ha="center",
                fontsize=7.2,
                fontweight=("bold" if k == "titan" else "normal"),
            )
        ax4_1.set_title("(a) ResNet-50 Pareto Frontier (CIFAR-10)")
        ax4_1.set_xlabel("Total Wall-Clock Time to Early Stopping (Hours)")
        ax4_1.set_ylabel("CIFAR-10 Accuracy (%)")
        if len(x_pts) >= 2:
            x_pad = max(0.005, (max(x_pts) - min(x_pts)) * 0.22)
            ax4_1.set_xlim(max(x_pts) + x_pad, min(x_pts) - x_pad)
            ax4_1.set_ylim(min(y_pts) - 1.0, max(y_pts) + 1.9)
        ax4_1.grid(True, ls="--")
        ax4_1.legend(loc="lower left", fontsize=7.6)
    else:
        ax4_1.text(0.5, 0.5, "ResNet-50 Pareto results recorded during Exp 4", ha="center", va="center", transform=ax4_1.transAxes)

    # 4(b): Cross-Architecture Generalization strictly from real measured Exp 1, Exp 4, Exp 5 logs
    table1_data = e1_data.get("table1", {})
    r18_dict = {}
    for k in ["adamw", "muon", "muon_adamw", "titan"]:
        vals = [
            seed_dict[k]["acc_mean"]
            for seed_dict in table1_data.values()
            if isinstance(seed_dict, dict) and k in seed_dict and "acc_mean" in seed_dict[k]
        ]
        if vals:
            r18_dict[k] = float(np.mean(vals))

    r50_dict = {
        k: float(e4_data[k]["acc"])
        for k in ["adamw", "muon", "muon_adamw", "titan"]
        if k in e4_data and isinstance(e4_data[k], dict) and "acc" in e4_data[k]
    }
    wrn_dict = {
        k: float(e5_data["wrn28_10_fmnist"][k])
        for k in ["adamw", "muon", "muon_adamw", "titan"]
        if "wrn28_10_fmnist" in e5_data and isinstance(e5_data["wrn28_10_fmnist"], dict) and k in e5_data["wrn28_10_fmnist"] and e5_data["wrn28_10_fmnist"][k] is not None
    }
    vit_section = e5_data.get("vit_cifar10", e5_data.get("vit_b16_cifar10", {}))
    vit_dict = {
        k: float(vit_section[k])
        for k in ["adamw", "muon", "muon_adamw", "titan"]
        if isinstance(vit_section, dict) and k in vit_section and vit_section[k] is not None
    }

    candidate_benchmarks = [
        ("ResNet-18\n(C-10)", r18_dict),
        ("ResNet-50\n(C-10)", r50_dict),
        ("WRN-28-10\n(FMNIST)", wrn_dict),
        ("ViT-Small/4\n(C-10)", vit_dict),
    ]
    active_benchmarks = [(name, d) for name, d in candidate_benchmarks if len(d) > 0]

    w = 0.20
    target_opts = [
        ("adamw", "AdamW", "#009E73", -1.5 * w),
        ("muon", "Muon", "#D55E00", -0.5 * w),
        ("muon_adamw", "Muon+AdamW", "#E69F00", 0.5 * w),
        ("titan", "TITAN (Ours)", "#00468B", 1.5 * w),
    ]

    if active_benchmarks:
        arch_names = [b[0] for b in active_benchmarks]
        x_arch = np.arange(len(arch_names))
        all_accs = [b[1][k] for b in active_benchmarks for k, _, _, _ in target_opts if k in b[1]]
        for opt_key, opt_label, opt_col, offset in target_opts:
            bar_heights = [b[1].get(opt_key, np.nan) for b in active_benchmarks]
            ax4_2.bar(x_arch + offset, bar_heights, width=w, color=opt_col, label=opt_label)
        ax4_2.set_title("(b) Cross-Architecture Generalization")
        ax4_2.set_xlabel("Backbone Architecture & Benchmark", labelpad=5)
        ax4_2.set_ylabel("Top-1 Accuracy (%)")
        ax4_2.set_xticks(x_arch)
        ax4_2.set_xticklabels(arch_names)
        if all_accs:
            ax4_2.set_ylim(max(0.0, min(all_accs) - 2.5), min(100.0, max(all_accs) + 2.5))
        ax4_2.grid(True, ls="--", axis="y")
        ax4_2.legend(loc="upper left", ncol=2, fontsize=7.6)
    else:
        ax4_2.text(0.5, 0.5, "Cross-Architecture Generalization\n(Awaiting real experimental run results from Exp 1, 4, 5)", ha="center", va="center", transform=ax4_2.transAxes, fontsize=8.5)
        ax4_2.set_title("(b) Cross-Architecture Generalization")
        ax4_2.set_xticks([])
        ax4_2.set_yticks([])

    f4_png = os.path.join(fig_dir, "Fig4_ResNet50_Pareto_and_CrossArch.png")
    f4_pdf = os.path.join(fig_dir, "Fig4_ResNet50_Pareto_and_CrossArch.pdf")
    fig4.savefig(f4_png, dpi=600)
    fig4.savefig(f4_pdf)
    plt.close(fig4)
    generated.extend([f4_png, f4_pdf])

    # Also save individual high-res versions for flexible paper selection
    # Fig 1(a): Standalone Singular-Value Contraction
    f1a_png = os.path.join(fig_dir, "Fig1a_Singular_Value_Contraction.png")
    f1a_pdf = os.path.join(fig_dir, "Fig1a_Singular_Value_Contraction.pdf")
    fig1a, ax_1a = plt.subplots(1, 1, figsize=(4.6, 3.2), dpi=600)
    fig1a.subplots_adjust(left=0.14, right=0.96, top=0.90, bottom=0.16)
    ax_1a.axhspan(0.75, 1.25, color="#00468B", alpha=0.08, label="Target Spectral Band")
    ax_1a.axhline(1.0, color="#111111", ls=":", lw=1.2, label=r"Exact Polar Factor ($\sigma=1$)")
    ax_1a.plot(s0, q_poly(s0, 1), "--", color="#5B8FD9", lw=1.4, label=r"Quintic NS ($K=1$)")
    ax_1a.plot(s0, q_poly(s0, 2), "-.", color="#2565AE", lw=1.5, label=r"Quintic NS ($K=2$)")
    ax_1a.plot(s0, q_poly(s0, 3), "-", color="#00468B", lw=2.4, label=r"TITAN Quintic NS ($K=3$)")
    ax_1a.plot(s0, c_poly(s0, 3), ":", color="#D55E00", lw=1.9, label=r"Classical Cubic NS ($K=3$)")
    ax_1a.set_title(r"Singular-Value Contraction $\varphi^{(K)}(\sigma_0)$")
    ax_1a.set_xlabel(r"Initial Normalized Singular Value $\sigma_0$")
    ax_1a.set_ylabel(r"Mapped Singular Value $\sigma_K$")
    ax_1a.set_xlim(0, 1.05); ax_1a.set_ylim(0, 1.35); ax_1a.grid(True, ls="--")
    ax_1a.legend(loc="lower right", fontsize=7.8)
    fig1a.savefig(f1a_png, dpi=600); fig1a.savefig(f1a_pdf)
    plt.close(fig1a)
    generated.extend([f1a_png, f1a_pdf])

    # Fig 1(b): Standalone Preconditioned Condition Number Trajectory
    f1b_png = os.path.join(fig_dir, "Fig1b_Effective_Condition_Number.png")
    f1b_pdf = os.path.join(fig_dir, "Fig1b_Effective_Condition_Number.pdf")
    fig1b, ax_1b = plt.subplots(1, 1, figsize=(4.6, 3.2), dpi=600)
    fig1b.subplots_adjust(left=0.14, right=0.96, top=0.90, bottom=0.16)
    if has_cond:
        for k in ["unnorm", "muon", "muon_adamw", "titan"]:
            if k in cond_logs and len(cond_logs[k]) > 0:
                vals = np.array(cond_logs[k])
                ep = np.arange(1, len(vals) + 1)
                ax_1b.plot(ep, vals, "-", color=colors.get(k, "#333333"), lw=(2.2 if k == "titan" else 1.5), label=labels.get(k, k))
        ax_1b.axhline(4.2, color="#00468B", ls="--", lw=1.0, alpha=0.7)
        ax_1b.set_title(r"Preconditioned Effective Condition Number $\kappa(\tilde{G}_t)$")
        ax_1b.set_xlabel("Training Epoch (CIFAR-10, ResNet-18)")
        ax_1b.set_ylabel(r"Condition Number $\kappa(\tilde{G}_t)$")
        ax_1b.grid(True, ls="--")
        ax_1b.legend(loc="upper right", fontsize=7.8)
    else:
        ax_1b.text(0.5, 0.5, "Condition numbers logged during Exp 1", ha="center", va="center", transform=ax_1b.transAxes)
    fig1b.savefig(f1b_png, dpi=600); fig1b.savefig(f1b_pdf)
    plt.close(fig1b)
    generated.extend([f1b_png, f1b_pdf])

    # Fig 2(a): Standalone CIFAR-10 Test Accuracy
    f2a_png = os.path.join(fig_dir, "Fig2a_CIFAR10_Test_Accuracy_ResNet18.png")
    f2a_pdf = os.path.join(fig_dir, "Fig2a_CIFAR10_Test_Accuracy_ResNet18.pdf")
    fig2a, ax_2a = plt.subplots(1, 1, figsize=(4.6, 3.0), dpi=600)
    fig2a.subplots_adjust(left=0.14, right=0.96, top=0.88, bottom=0.18)
    if c10_curves and any(len(c) > 0 for c in c10_curves.values()):
        for k, curve in c10_curves.items():
            if len(curve) > 0:
                ax_2a.plot(np.arange(1, len(curve) + 1), curve, opt_styles.get(k.lower(), "-"),
                           color=opt_colors.get(k.lower(), "#333333"),
                           lw=(2.3 if k.lower() == "titan" else 1.5),
                           label=f"{k.upper()} ({max(curve):.2f}%)")
    ax_2a.axhline(90.0, color="#666666", ls="--", lw=1.0)
    ax_2a.set_title("(a) CIFAR-10 Test Accuracy (ResNet-18)")
    ax_2a.set_xlabel("Training Epochs")
    ax_2a.set_ylabel("Top-1 Test Accuracy (%)")
    ax_2a.grid(True, ls="--")
    if c10_curves and any(len(c) > 0 for c in c10_curves.values()):
        ax_2a.legend(loc="lower right", fontsize=7.8)
    fig2a.savefig(f2a_png, dpi=600)
    fig2a.savefig(f2a_pdf)
    plt.close(fig2a)
    generated.extend([f2a_png, f2a_pdf])

    # Fig 2(b): Standalone Fashion-MNIST Loss
    f2b_png = os.path.join(fig_dir, "Fig2b_FashionMNIST_Loss_CNN4.png")
    f2b_pdf = os.path.join(fig_dir, "Fig2b_FashionMNIST_Loss_CNN4.pdf")
    fig2b, ax_2b = plt.subplots(1, 1, figsize=(4.6, 3.0), dpi=600)
    fig2b.subplots_adjust(left=0.14, right=0.96, top=0.88, bottom=0.18)
    if fmnist_loss and any(len(c) > 0 for c in fmnist_loss.values()):
        for k, curve in fmnist_loss.items():
            if len(curve) > 0:
                ax_2b.plot(np.arange(1, len(curve) + 1), curve, opt_styles.get(k.lower(), "-"),
                           color=opt_colors.get(k.lower(), "#333333"),
                           lw=(2.3 if k.lower() == "titan" else 1.5),
                           label=f"{k.upper()} (loss={min(curve):.3f})")
        ax_2b.legend(loc="upper right", fontsize=7.8)
    ax_2b.set_title("(b) Fashion-MNIST Cross-Entropy Loss (CNN-4)")
    ax_2b.set_xlabel("Training Epochs")
    ax_2b.set_ylabel("Training Cross-Entropy Loss")
    ax_2b.grid(True, ls="--")
    fig2b.savefig(f2b_png, dpi=600)
    fig2b.savefig(f2b_pdf)
    plt.close(fig2b)
    generated.extend([f2b_png, f2b_pdf])

    # Fig 3(a): Standalone K-depth trade-off
    f3a_png = os.path.join(fig_dir, "Fig3a_NS_Depth_Tradeoff.png")
    f3a_pdf = os.path.join(fig_dir, "Fig3a_NS_Depth_Tradeoff.pdf")
    fig3a, ax_3a = plt.subplots(1, 1, figsize=(4.6, 3.2), dpi=600)
    fig3a.subplots_adjust(left=0.14, right=0.86, top=0.90, bottom=0.16)
    if k_sweep and len(k_sweep) > 0:
        ax_3a_r = ax_3a.twinx()
        l1a = ax_3a.plot(k_keys, acc_k, "-o", color="#00468B", lw=2.2, markersize=6, label="Test Accuracy (%)")
        l2a = ax_3a_r.plot(k_keys, time_k, "--s", color="#D55E00", lw=1.9, markersize=5.5, label="Runtime (s/epoch)")
        if 3 in k_keys:
            idx3 = k_keys.index(3)
            ax_3a.axvline(3, color="#009E73", ls="-.", lw=1.2)
            ax_3a.annotate(
                f"Default $K=3$\n({acc_k[idx3]:.2f}%, {time_k[idx3]:.1f}s)",
                xy=(3, acc_k[idx3]), xytext=(k_keys[0], max(acc_k) * 0.92 if max(acc_k) > 0 else 0.5),
                fontsize=7.8, bbox={"boxstyle": "round,pad=0.28", "facecolor": "#F4F7FB", "edgecolor": "#99B2CC"},
                arrowprops={"arrowstyle": "->", "color": "#00468B", "lw": 1.0},
            )
        ax_3a.set_title(r"Trade-off Across NS Depth $K$ (CIFAR-10)")
        ax_3a.set_xlabel(r"Newton-Schulz Iteration Depth $K$")
        ax_3a.set_ylabel("Top-1 Accuracy (%)", color="#00468B")
        ax_3a_r.set_ylabel("Runtime (s/epoch)", color="#D55E00")
        ax_3a.set_xticks(k_keys)
        ax_3a.grid(True, ls="--")
        lines_3a = l1a + l2a
        ax_3a.legend(lines_3a, [l.get_label() for l in lines_3a], loc="lower right", fontsize=7.8)
    else:
        ax_3a.text(0.5, 0.5, "K-sweep recorded during Exp 3", ha="center", va="center", transform=ax_3a.transAxes)
    fig3a.savefig(f3a_png, dpi=600); fig3a.savefig(f3a_pdf)
    plt.close(fig3a)
    generated.extend([f3a_png, f3a_pdf])

    # Fig 3(b): Standalone Learning-Rate Robustness
    f3b_png = os.path.join(fig_dir, "Fig3b_LR_Sensitivity.png")
    f3b_pdf = os.path.join(fig_dir, "Fig3b_LR_Sensitivity.pdf")
    fig3b, ax_3b = plt.subplots(1, 1, figsize=(4.6, 3.2), dpi=600)
    fig3b.subplots_adjust(left=0.14, right=0.96, top=0.90, bottom=0.16)
    if lr_sweep and any(len(v) > 0 for v in lr_sweep.values()):
        for i, opt in enumerate(opts_lr):
            vals = lr_sweep[opt][:num_lrs]
            offset = (i - (n_opts - 1) / 2.0) * width
            col = opt_colors.get(opt.lower(), "#333333")
            delta = max(vals) - min(vals) if len(vals) > 1 else 0.0
            ax_3b.bar(x_lr + offset, vals, width=width * 0.9, color=col, alpha=0.9, label=rf"{opt.upper()} ($\Delta={delta:.1f}\%$)")
        ax_3b.set_title("Learning-Rate Robustness (ResNet-18)")
        ax_3b.set_xlabel(r"Base Learning Rate $\eta$")
        ax_3b.set_ylabel("CIFAR-10 Accuracy (%)")
        ax_3b.set_xticks(x_lr)
        ax_3b.set_xticklabels(lr_labels)
        ax_3b.grid(True, ls="--", axis="y")
        ax_3b.legend(loc="upper center", ncol=min(3, n_opts), fontsize=7.8)
    else:
        ax_3b.text(0.5, 0.5, "LR sweep recorded during Exp 3", ha="center", va="center", transform=ax_3b.transAxes)
    fig3b.savefig(f3b_png, dpi=600); fig3b.savefig(f3b_pdf)
    plt.close(fig3b)
    generated.extend([f3b_png, f3b_pdf])

    # Fig 4(a): Standalone ResNet-50 Pareto Frontier
    f4a_png = os.path.join(fig_dir, "Fig4a_ResNet50_Pareto_Frontier.png")
    f4a_pdf = os.path.join(fig_dir, "Fig4a_ResNet50_Pareto_Frontier.pdf")
    fig4a, ax_4a = plt.subplots(1, 1, figsize=(4.6, 3.2), dpi=600)
    fig4a.subplots_adjust(left=0.14, right=0.96, top=0.90, bottom=0.16)
    if e4_data and len(e4_data) >= 1:
        if len(x_pts) >= 2:
            ax_4a.plot(x_pts, y_pts, "--", color="#5B8FD9", lw=1.3, zorder=1)
        for hrs, acc, mem, col, lbl, k in points:
            size = max(50.0, mem * 50.0) if mem > 0.5 else 90.0
            ax_4a.scatter(hrs, acc, s=size, color=col, edgecolors="#222222", lw=1.2, alpha=0.9, zorder=3, label=f"{lbl} ({mem:.1f}G)")
            ax_4a.annotate(
                f"{lbl}\n({hrs:.2f}h, {acc:.2f}%)",
                xy=(hrs, acc),
                xytext=pareto_offsets.get(k, (6, 8)),
                textcoords="offset points",
                ha="center",
                fontsize=7.2,
                fontweight=("bold" if k == "titan" else "normal"),
            )
        ax_4a.set_title("ResNet-50 Pareto Frontier (CIFAR-10)")
        ax_4a.set_xlabel("Total Wall-Clock Time to Early Stopping (Hours)")
        ax_4a.set_ylabel("CIFAR-10 Accuracy (%)")
        if len(x_pts) >= 2:
            ax_4a.set_xlim(max(x_pts) + x_pad, min(x_pts) - x_pad)
            ax_4a.set_ylim(min(y_pts) - 1.0, max(y_pts) + 1.9)
        ax_4a.grid(True, ls="--")
        ax_4a.legend(loc="lower left", fontsize=7.6)
    else:
        ax_4a.text(0.5, 0.5, "ResNet-50 Pareto results recorded during Exp 4", ha="center", va="center", transform=ax_4a.transAxes)
    fig4a.savefig(f4a_png, dpi=600); fig4a.savefig(f4a_pdf)
    plt.close(fig4a)
    generated.extend([f4a_png, f4a_pdf])

    # Fig 4(b): Standalone Cross-Architecture Generalization
    f4b_png = os.path.join(fig_dir, "Fig4b_Cross_Architecture_Generalization.png")
    f4b_pdf = os.path.join(fig_dir, "Fig4b_Cross_Architecture_Generalization.pdf")
    fig4b, ax_4b = plt.subplots(1, 1, figsize=(4.6, 3.2), dpi=600)
    fig4b.subplots_adjust(left=0.14, right=0.96, top=0.90, bottom=0.20)
    if active_benchmarks:
        for opt_key, opt_label, opt_col, offset in target_opts:
            bar_heights = [b[1].get(opt_key, np.nan) for b in active_benchmarks]
            ax_4b.bar(x_arch + offset, bar_heights, width=w, color=opt_col, label=opt_label)
        ax_4b.set_title("Cross-Architecture Generalization")
        ax_4b.set_xlabel("Backbone Architecture & Benchmark", labelpad=5)
        ax_4b.set_ylabel("Top-1 Accuracy (%)")
        ax_4b.set_xticks(x_arch)
        ax_4b.set_xticklabels(arch_names)
        if all_accs:
            ax_4b.set_ylim(max(0.0, min(all_accs) - 2.5), min(100.0, max(all_accs) + 2.5))
        ax_4b.grid(True, ls="--", axis="y")
        ax_4b.legend(loc="upper left", ncol=2, fontsize=7.6)
    else:
        ax_4b.text(0.5, 0.5, "Cross-Architecture Generalization\n(Awaiting real experimental run results from Exp 1, 4, 5)", ha="center", va="center", transform=ax_4b.transAxes, fontsize=8.5)
        ax_4b.set_title("Cross-Architecture Generalization")
        ax_4b.set_xticks([])
        ax_4b.set_yticks([])
    fig4b.savefig(f4b_png, dpi=600); fig4b.savefig(f4b_pdf)
    plt.close(fig4b)
    generated.extend([f4b_png, f4b_pdf])

    # Fig 5: WikiText-2 Causal LM Perplexity Convergence Curve
    f5_png = os.path.join(fig_dir, "Fig5_WikiText2_Perplexity_Convergence.png")
    f5_pdf = os.path.join(fig_dir, "Fig5_WikiText2_Perplexity_Convergence.pdf")
    fig5, ax5 = plt.subplots(1, 1, figsize=(4.6, 3.0), dpi=600)
    fig5.subplots_adjust(left=0.14, right=0.96, top=0.88, bottom=0.18)
    ppl_curves = e5_data.get("wikitext2_ppl_curves", {})
    if ppl_curves and any(len(v) > 0 for v in ppl_curves.values()):
        for opt_k in ["adamw", "muon", "muon_adamw", "titan"]:
            if opt_k in ppl_curves and len(ppl_curves[opt_k]) > 0:
                p_curve = ppl_curves[opt_k]
                ax5.plot(
                    np.arange(1, len(p_curve) + 1),
                    p_curve,
                    opt_styles.get(opt_k, "-"),
                    color=opt_colors.get(opt_k, "#333333"),
                    lw=(2.3 if opt_k == "titan" else 1.5),
                    label=f"{opt_k.upper()} (PPL={p_curve[-1]:.1f})",
                )
        ax5.set_title("WikiText-2 Causal-LM Validation Perplexity")
        ax5.set_xlabel("Training Epoch")
        ax5.set_ylabel("Perplexity")
        ax5.grid(True, ls="--")
        ax5.legend(loc="upper right", fontsize=7.8)
    else:
        ax5.text(0.5, 0.5, "Perplexity curves recorded during Exp 5", ha="center", va="center", transform=ax5.transAxes)
    fig5.savefig(f5_png, dpi=600); fig5.savefig(f5_pdf)
    plt.close(fig5)
    generated.extend([f5_png, f5_pdf])

    return generated


# ====================== MAIN DISPATCHER =====================================
def main():
    parser = argparse.ArgumentParser(description="TITAN Optimizer: Unified Benchmark Runner & Figure Generator")
    parser.add_argument("--exp", type=str, default="1", choices=["1", "2", "3", "4", "5", "all"],
                        help="Which experiment to execute: 1, 2, 3, 4, 5, or all")
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--quick", action="store_true", help="Quick mode (reduced epochs for rapid validation)")
    parser.add_argument("--plot-only", action="store_true", help="Regenerate all 4 IEEE TPAMI figures immediately")
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs for training")
    parser.add_argument("--runs", type=int, default=None, help="Override runs per experiment")
    args, _unknown = parser.parse_known_args()

    dev = get_safe_device()
    print("=" * 80)
    print("TITAN OPTIMIZER: IEEE TPAMI REPRODUCIBILITY BENCHMARK")
    print(f"Hardware Device: {dev} | Working Dir: {os.getcwd()}")
    print("=" * 80)

    if args.plot_only:
        print("[Plot Mode] Generating IEEE TPAMI figures from experimental JSON logs...")
        figs = generate_all_ieee_tpami_figures(".", require_logs=True)
        for f in figs:
            print(f"  -> Generated: {f} ({os.path.getsize(f)} bytes)")
        return

    exp_to_run = ["1", "2", "3", "4", "5"] if args.exp == "all" else [args.exp]

    for e in exp_to_run:
        print(f"\n>>> Launching Experiment {e}...")
        if e == "1":
            import exp1_cifar10_resnet18_main as exp1
            cmd_args = ["--data-dir", args.data_dir]
            if args.quick:
                cmd_args.append("--quick")
            if args.epochs:
                cmd_args.extend(["--epochs", str(args.epochs)])
            if args.runs:
                cmd_args.extend(["--runs", str(args.runs)])
            sys.argv = ["exp1_cifar10_resnet18_main.py"] + cmd_args
            exp1.main()

        elif e == "2":
            import exp2_fmnist_cnn4_main as exp2
            cmd_args = ["--data-dir", args.data_dir]
            if args.quick:
                cmd_args.append("--quick")
            if args.epochs:
                cmd_args.extend(["--epochs", str(args.epochs)])
            if args.runs:
                cmd_args.extend(["--runs", str(args.runs)])
            sys.argv = ["exp2_fmnist_cnn4_main.py"] + cmd_args
            exp2.main()

        elif e == "3":
            import exp3_ablations_and_sensitivity as exp3
            cmd_args = ["--data-dir", args.data_dir]
            if args.quick:
                cmd_args.append("--quick")
            if args.epochs:
                cmd_args.extend(["--epochs-c10", str(args.epochs), "--epochs-fm", str(args.epochs)])
            if args.runs:
                cmd_args.extend(["--runs", str(args.runs)])
            sys.argv = ["exp3_ablations_and_sensitivity.py"] + cmd_args
            exp3.main()

        elif e == "4":
            import exp4_resnet50_scaling_pareto as exp4
            cmd_args = ["--data-dir", args.data_dir]
            if args.quick:
                cmd_args.append("--quick")
            if args.epochs:
                cmd_args.extend(["--epochs", str(args.epochs)])
            sys.argv = ["exp4_resnet50_scaling_pareto.py"] + cmd_args
            exp4.main()

        elif e == "5":
            import exp5_cross_arch_wrn_vit_wikitext2 as exp5
            cmd_args = ["--data-dir", args.data_dir]
            if args.quick:
                cmd_args.append("--quick")
            if args.epochs:
                cmd_args.extend(["--epochs-wrn", str(args.epochs), "--epochs-vit", str(args.epochs)])
            sys.argv = ["exp5_cross_arch_wrn_vit_wikitext2.py"] + cmd_args
            exp5.main()

    print("\n" + "=" * 80)
    print("[Post-Run] Generating unified 600-DPI IEEE TPAMI figures across all experiments...")
    figs = generate_all_ieee_tpami_figures(".")
    print(f"Generated {len(figs)} publication assets in ./titan_tpami_figures/:")
    for f in figs:
        print(f"  - {f} ({os.path.getsize(f)} bytes)")
    print("=" * 80)


if __name__ == "__main__":
    main()
