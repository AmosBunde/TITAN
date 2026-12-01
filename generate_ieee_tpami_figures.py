#!/usr/bin/env python3
"""
TITAN IEEE TPAMI Publication Figure Generator
=============================================
Generates camera-ready publication-grade figures strictly from measured
experimental JSON logs in `./outputs_exp*/` (zero synthetic fallbacks).

Outputs (600 DPI PNG + Vector PDF with Type 42 fonts):
  • Figure 1: Singular-value contraction & measured condition number trajectory (Exp 1)
  • Figure 2: Top-1 test accuracy & training cross-entropy loss trajectories (Exp 1 & 2)
  • Figure 3: Truncation depth K trade-off & learning-rate robustness (Exp 3)
  • Figure 4: ResNet-50 Pareto frontier & cross-architecture generalization (Exp 1, 4, 5)
  • Figure 5: Component-wise ablation accuracy & per-epoch latency (Exp 3)
  • Figure 6: WikiText-2 validation perplexity convergence curves (Exp 5)
"""

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker


def configure_tpami_style():
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif", "Computer Modern Roman"],
            "mathtext.fontset": "cm",
            "font.size": 10.5,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.labelweight": "bold",
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.0,
            "legend.title_fontsize": 9.5,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#CCCCCC",
            "figure.titlesize": 12.5,
            "figure.titleweight": "bold",
            "lines.linewidth": 1.9,
            "lines.markersize": 5.5,
            "axes.linewidth": 1.1,
            "axes.grid": True,
            "grid.alpha": 0.35,
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 600,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.05,
        }
    )


COLORS = {
    "TITAN": "#C8102E",
    "Muon": "#E66101",
    "MUON": "#E66101",
    "Muon+AdamW": "#F59E0B",
    "MUON_ADAMW": "#F59E0B",
    "AdamW": "#128264",
    "ADAMW": "#128264",
    "Adam": "#457B9D",
    "ADAM": "#457B9D",
    "SGD": "#2B2D42",
    "SGD+Mom": "#2B2D42",
    "Raw_NS": "#8D99AE",
}


def _require_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(
            f"Required measured benchmark log not found: {path}. "
            "Run the corresponding experiment script (or `python benchmark.py --exp all`) first."
        )
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid JSON in benchmark log {path}: {exc}") from exc
    if not isinstance(data, dict) or not data:
        raise ValueError(f"Benchmark log {path} is empty.")
    return data


def _require_nonempty(mapping: dict, key: str, source: Path):
    val = mapping.get(key)
    if not val:
        raise ValueError(
            f"Benchmark log {source} is missing non-empty '{key}' measurements."
        )
    return val


def save_publication_figure(fig, out_stem: Path):
    """Save both 600 DPI PNG and Vector PDF."""
    png_path = out_stem.with_suffix(".png")
    pdf_path = out_stem.with_suffix(".pdf")
    fig.savefig(png_path, dpi=600)
    fig.savefig(pdf_path)
    plt.close(fig)
    print(
        f"  [Output] Saved: {png_path.name} (600 DPI) & {pdf_path.name} (Vector PDF)",
        flush=True,
    )


def _format_lr_label(lr_val: float) -> str:
    exp = int(np.floor(np.log10(lr_val)))
    mantissa = lr_val / (10.0 ** exp)
    if abs(mantissa - 1.0) < 1e-6:
        return rf"$10^{{{exp}}}$"
    return rf"${mantissa:.1g}\times 10^{{{exp}}}$"


# ===========================================================================
# FIGURE 1: Singular-Value Contraction & Measured Condition Number Trajectory
# ===========================================================================
def make_figure_1(out_dir: Path, log_dir: Path = Path(".")):
    e1_json = log_dir / "outputs_exp1/table1_cifar10_resnet18_results.json"
    e1 = _require_json(e1_json)
    cond_logs = _require_nonempty(e1, "cond_logs", e1_json)
    if not any(len(v) > 0 for v in cond_logs.values()):
        raise ValueError(f"No condition-number trajectories recorded in {e1_json}.")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))

    # --- Panel (a): Exact Polynomial Contraction Mapping ---
    s0 = np.linspace(0.0, 1.15, 600)
    a, b, c = 3.4445, -4.7750, 2.0315

    def phi_quintic(s):
        return a * s + b * (s**3) + c * (s**5)

    def phi_cubic(s):
        return 1.5 * s - 0.5 * (s**3)

    q1 = phi_quintic(s0)
    q2 = phi_quintic(np.clip(q1, 0, 1.25))
    q3 = phi_quintic(np.clip(q2, 0, 1.25))
    q5 = phi_quintic(np.clip(phi_quintic(np.clip(q3, 0, 1.25)), 0, 1.25))
    c3 = phi_cubic(phi_cubic(phi_cubic(s0)))

    ax1.axhspan(0.75, 1.25, color=COLORS["TITAN"], alpha=0.08, label="Target Band [0.75, 1.25]")
    ax1.axhline(1.0, color="#222222", linestyle=":", linewidth=1.4, label=r"Exact Polar ($\sigma = 1$)")
    ax1.plot(s0, q1, color="#F4A261", linestyle="--", linewidth=1.6, label="Quintic NS ($K=1$)")
    ax1.plot(s0, q3, color="#E76F51", linestyle="-.", linewidth=1.9, label="Quintic NS ($K=3$)")
    ax1.plot(s0, q5, color=COLORS["TITAN"], linestyle="-", linewidth=2.4, label="TITAN Quintic NS ($K=5$)")
    ax1.plot(s0, c3, color=COLORS["Muon"], linestyle=":", linewidth=2.0, label="Classical Cubic NS ($K=3$)")

    ax1.set_title(r"(a) Singular-Value Contraction $\phi^{(K)}(\sigma_0)$", pad=8)
    ax1.set_xlabel(r"Initial Normalized Singular Value $\sigma_0$")
    ax1.set_ylabel(r"Orthogonalized Singular Value $\sigma_K$")
    ax1.set_xlim(0.0, 1.15)
    ax1.set_ylim(0.0, 1.45)
    ax1.legend(loc="lower right", framealpha=0.92, fontsize=8.0)

    # --- Panel (b): Measured Condition Number Trajectory ---
    for opt_key, col, lbl, lw, ls in [
        ("titan", COLORS["TITAN"], "TITAN (Measured)", 2.6, "-"),
        ("muon_adamw", COLORS["MUON_ADAMW"], "Muon + Aux AdamW", 2.0, "-."),
        ("muon", COLORS["Muon"], "Muon (Measured)", 2.0, "--"),
        ("unnorm", COLORS["Raw_NS"], "Pre-NS Momentum", 1.8, ":"),
    ]:
        vals = cond_logs.get(opt_key, [])
        if len(vals) > 0:
            y = np.asarray(vals, dtype=float)
            x = np.arange(1, len(y) + 1)
            ax2.plot(
                x, y, color=col, linewidth=lw, linestyle=ls,
                label=f"{lbl} (Mean={np.mean(y):.2f})",
            )

    ax2.set_title(r"(b) Effective Condition Number $\kappa(\tilde{G}_t)$ (ResNet-18)", pad=8)
    ax2.set_xlabel("Training Epochs")
    ax2.set_ylabel(r"Effective Condition Number $\kappa(\tilde{G}_t)$")
    ax2.set_yscale("log")
    ax2.yaxis.set_major_formatter(mticker.ScalarFormatter())
    ax2.legend(loc="upper right", framealpha=0.92, fontsize=8.0)

    fig.tight_layout()
    save_publication_figure(fig, out_dir / "fig1_spectral_conditioning")


# ===========================================================================
# FIGURE 2: Test Accuracy Trajectories & Training Loss Descent
# ===========================================================================
def make_figure_2(out_dir: Path, log_dir: Path = Path(".")):
    e1_json = log_dir / "outputs_exp1/table1_cifar10_resnet18_results.json"
    e2_json = log_dir / "outputs_exp2/table2_fmnist_cnn4_results.json"
    e1 = _require_json(e1_json)
    e2 = _require_json(e2_json)

    c10_curves = e1.get("acc_curves_seed42", e1.get("test_acc_curves", {}))
    if not c10_curves or not any(len(c) > 0 for c in c10_curves.values()):
        raise ValueError(f"No CIFAR-10 accuracy trajectories found in {e1_json}.")
    fmnist_loss = _require_nonempty(e2, "loss_curves", e2_json)
    if not any(len(c) > 0 for c in fmnist_loss.values()):
        raise ValueError(f"No Fashion-MNIST loss trajectories found in {e2_json}.")

    opt_colors = {
        "titan": COLORS["TITAN"],
        "muon_adamw": COLORS["MUON_ADAMW"],
        "muon": COLORS["Muon"],
        "adamw": COLORS["AdamW"],
        "adam": COLORS["Adam"],
        "sgd": COLORS["SGD"],
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))

    for k, curve in c10_curves.items():
        if len(curve) > 0:
            ax1.plot(
                np.arange(1, len(curve) + 1),
                curve,
                color=opt_colors.get(k.lower(), "#333333"),
                linewidth=(2.6 if k.lower() == "titan" else 1.8),
                label=f"{k.upper()} (Max: {max(curve):.2f}%)",
            )
    ax1.axhline(90.0, color="#333333", linestyle=":", linewidth=1.2, alpha=0.75)
    ax1.set_title(r"(a) Top-1 Test Accuracy on CIFAR-10 (ResNet-18)", pad=8)
    ax1.set_xlabel("Training Epochs")
    ax1.set_ylabel("Top-1 Test Accuracy (%)")
    ax1.legend(loc="lower right", framealpha=0.94, fontsize=8.0)

    for k, curve in fmnist_loss.items():
        if len(curve) > 0:
            ax2.plot(
                np.arange(1, len(curve) + 1),
                curve,
                color=opt_colors.get(k.lower(), "#333333"),
                linewidth=(2.6 if k.lower() == "titan" else 1.8),
                label=f"{k.upper()} (Min: {min(curve):.3f})",
            )
    ax2.set_title(r"(b) Training Cross-Entropy Loss on Fashion-MNIST (CNN-4)", pad=8)
    ax2.set_xlabel("Training Epochs")
    ax2.set_ylabel("Training Cross-Entropy Loss")
    ax2.legend(loc="upper right", framealpha=0.94, fontsize=8.0)

    fig.tight_layout()
    save_publication_figure(fig, out_dir / "fig2_convergence_trajectories")


# ===========================================================================
# FIGURE 3: Truncation Depth K Trade-off & Learning-Rate Robustness
# ===========================================================================
def make_figure_3(out_dir: Path, log_dir: Path = Path(".")):
    e3_json = log_dir / "outputs_exp3/table4_ablation_and_fig3_results.json"
    e3 = _require_json(e3_json)
    k_sweep = _require_nonempty(e3, "k_sweep", e3_json)
    lr_sweep = _require_nonempty(e3, "lr_sweep", e3_json)

    k_keys = sorted(int(k) for k in k_sweep)
    k_acc = np.array([k_sweep[str(k)]["acc"] for k in k_keys], dtype=float)
    k_time = np.array([k_sweep[str(k)]["time_s"] for k in k_keys], dtype=float)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    ax1_twin = ax1.twinx()

    ax1.plot(k_keys, k_acc, "-o", color=COLORS["TITAN"], linewidth=2.4, markersize=7.0, label="Top-1 Test Accuracy (%)")
    ax1_twin.plot(k_keys, k_time, "--s", color=COLORS["Muon"], linewidth=2.1, markersize=6.5, label="Per-Epoch Wall Time (s)")
    ax1.set_title(r"(a) Accuracy vs. Latency Across Newton–Schulz Steps $K$", pad=8)
    ax1.set_xlabel(r"Newton–Schulz Iteration Depth $K$")
    ax1.set_ylabel("Top-1 Test Accuracy (%)", color=COLORS["TITAN"])
    ax1_twin.set_ylabel("Per-Epoch Wall-Clock Time (s)", color=COLORS["Muon"])
    ax1.set_xticks(k_keys)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_twin.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="lower right", framealpha=0.92, fontsize=8.0)

    opts_present = [o for o in ["titan", "muon_adamw", "muon", "adamw", "sgd"] if o in lr_sweep and len(lr_sweep[o]) > 0]
    if not opts_present:
        opts_present = [o for o, vals in lr_sweep.items() if len(vals) > 0]
    if not opts_present:
        raise ValueError(f"Empty lr_sweep values in {e3_json}.")

    num_lrs = max(len(lr_sweep[o]) for o in opts_present)
    lr_vals = e3.get("lr_values", [])
    if len(lr_vals) >= num_lrs:
        lr_labels = [_format_lr_label(float(v)) for v in lr_vals[:num_lrs]]
    else:
        lr_labels = [f"LR-{i + 1}" for i in range(num_lrs)]

    x_idx = np.arange(num_lrs)
    n_opts = len(opts_present)
    width = 0.8 / max(1, n_opts)
    for i, opt in enumerate(opts_present):
        vals = lr_sweep[opt][:num_lrs]
        offset = (i - (n_opts - 1) / 2.0) * width
        col = COLORS.get(opt.upper(), COLORS.get(opt.capitalize(), "#333333"))
        delta = max(vals) - min(vals) if len(vals) > 1 else 0.0
        ax2.bar(
            x_idx + offset,
            vals,
            width * 0.9,
            color=col,
            edgecolor="black",
            linewidth=0.6,
            label=rf"{opt.upper()} ($\Delta={delta:.1f}\%$)",
        )

    ax2.set_title(r"(b) Learning-Rate Robustness (ResNet-18)", pad=8)
    ax2.set_xlabel(r"Base Learning Rate $\eta$")
    ax2.set_ylabel("Top-1 Test Accuracy (%)")
    ax2.set_xticks(x_idx)
    ax2.set_xticklabels(lr_labels)
    ax2.set_ylim(0.0, 106.0)
    ax2.legend(loc="upper left", ncol=min(3, n_opts), framealpha=0.92, fontsize=7.8)

    fig.tight_layout()
    save_publication_figure(fig, out_dir / "fig3_ablation_sensitivity")


# ===========================================================================
# FIGURE 4: Pareto Frontier & Cross-Architecture Generalization
# ===========================================================================
def make_figure_4(out_dir: Path, log_dir: Path = Path(".")):
    e1_json = log_dir / "outputs_exp1/table1_cifar10_resnet18_results.json"
    e4_json = log_dir / "outputs_exp4/table3_resnet50_pareto_results.json"
    e5_json = log_dir / "outputs_exp5/cross_arch_and_wikitext2_results.json"
    e1 = _require_json(e1_json)
    e4 = _require_json(e4_json)
    e5 = _require_json(e5_json)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))

    points = []
    for k, v in e4.items():
        if not isinstance(v, dict) or "acc" not in v:
            continue
        hrs = v.get("hours", v.get("time_s", 0.0) / 3600.0)
        acc = v["acc"]
        mem = max(0.5, v.get("mem_gb", 1.0))
        col = COLORS.get(k.upper(), COLORS.get(k.capitalize(), "#333333"))
        points.append((hrs, acc, mem, col, k.upper()))

    if not points:
        raise ValueError(f"No ResNet-50 Pareto entries found in {e4_json}.")

    points_sorted = sorted(points, key=lambda p: p[0], reverse=True)
    if len(points_sorted) >= 2:
        ax1.plot([p[0] for p in points_sorted], [p[1] for p in points_sorted], "--", color="#5B8FD9", linewidth=1.3)

    pareto_offsets = {
        "TITAN": (10, 12),
        "MUON_ADAMW": (-4, -22),
        "MUON": (14, 12),
        "ADAMW": (-12, 12),
        "SGD": (-32, 14),
    }
    for hrs, acc, mem, col, name in points:
        ax1.scatter(hrs, acc, s=mem * 65.0, color=col, edgecolors="#111111", linewidth=1.3, zorder=5)
        ax1.annotate(
            f"{name} ({acc:.2f}%, {hrs:.2f}h)",
            xy=(hrs, acc),
            xytext=pareto_offsets.get(name, (0, -18 if acc < 90.0 else 12)),
            textcoords="offset points",
            ha="center",
            fontsize=7.8,
            fontweight="bold",
            color=col,
            bbox={"boxstyle": "round,pad=0.2", "fc": "#FFFFFF", "ec": col, "lw": 0.7, "alpha": 0.92},
        )

    hrs_vals = [p[0] for p in points]
    acc_vals = [p[1] for p in points]
    ax1.set_title(r"(a) Compute–Accuracy Pareto Frontier on ResNet-50", pad=8)
    ax1.set_xlabel("Total Training Time (Hours)")
    ax1.set_ylabel("Top-1 Test Accuracy (%)")
    x_pad = max(0.006, (max(hrs_vals) - min(hrs_vals)) * 0.22)
    ax1.set_xlim(max(hrs_vals) + x_pad, min(hrs_vals) - x_pad)
    ax1.set_ylim(min(acc_vals) - 1.1, max(acc_vals) + 1.1)
    ax1.scatter([], [], s=4.2 * 65.0, color="#AAAAAA", edgecolors="#222222", label="Bubble size = Peak GPU Memory (GB)")
    ax1.legend(loc="lower left", framealpha=0.92, fontsize=8.0)

    table1_data = e1.get("table1", {})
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
        k: float(e4[k]["acc"])
        for k in ["adamw", "muon", "muon_adamw", "titan"]
        if k in e4 and isinstance(e4[k], dict) and "acc" in e4[k]
    }
    wrn_dict = {
        k: float(e5["wrn28_10_fmnist"][k])
        for k in ["adamw", "muon", "muon_adamw", "titan"]
        if isinstance(e5.get("wrn28_10_fmnist"), dict) and e5["wrn28_10_fmnist"].get(k) is not None
    }
    vit_section = e5.get("vit_cifar10", e5.get("vit_b16_cifar10", {}))
    vit_dict = {
        k: float(vit_section[k])
        for k in ["adamw", "muon", "muon_adamw", "titan"]
        if isinstance(vit_section, dict) and vit_section.get(k) is not None
    }

    candidate_benchmarks = [
        ("ResNet-18\n(CIFAR-10)", r18_dict),
        ("ResNet-50\n(CIFAR-10)", r50_dict),
        ("WRN-28-10\n(Fashion-MNIST)", wrn_dict),
        ("ViT-Small/4\n(CIFAR-10)", vit_dict),
    ]
    active_benchmarks = [(name, d) for name, d in candidate_benchmarks if len(d) > 0]
    if not active_benchmarks:
        raise ValueError("No cross-architecture accuracy results found across Exp 1, 4, 5.")

    bw = 0.20
    target_opts = [
        ("adamw", "AdamW", COLORS["AdamW"], -1.5 * bw),
        ("muon", "Muon", COLORS["Muon"], -0.5 * bw),
        ("muon_adamw", "Muon+AdamW", COLORS["MUON_ADAMW"], 0.5 * bw),
        ("titan", "TITAN (Ours)", COLORS["TITAN"], 1.5 * bw),
    ]
    arch_names = [b[0] for b in active_benchmarks]
    x_arch = np.arange(len(arch_names))
    all_accs = [b[1][k] for b in active_benchmarks for k, _, _, _ in target_opts if k in b[1]]

    for opt_key, opt_label, opt_col, offset in target_opts:
        bar_heights = [b[1].get(opt_key, np.nan) for b in active_benchmarks]
        rects = ax2.bar(
            x_arch + offset, bar_heights, bw, color=opt_col, edgecolor="black", linewidth=0.6, label=opt_label
        )
        if opt_key == "titan":
            for r, val in zip(rects, bar_heights):
                if not np.isnan(val):
                    ax2.text(
                        r.get_x() + r.get_width() / 2.0, val + 0.35, f"{val:.1f}%",
                        ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=COLORS["TITAN"],
                    )

    ax2.set_title(r"(b) Cross-Architecture Generalization", pad=8)
    ax2.set_xlabel("Model Architecture & Benchmark Dataset")
    ax2.set_ylabel("Top-1 Test Accuracy (%)")
    ax2.set_xticks(x_arch)
    ax2.set_xticklabels(arch_names, fontsize=8.8)
    if all_accs:
        ax2.set_ylim(max(0.0, min(all_accs) - 5.0), 104.0)
    ax2.legend(loc="upper right", ncol=2, framealpha=0.92, fontsize=7.8)

    fig.tight_layout()
    save_publication_figure(fig, out_dir / "fig4_pareto_architectures")


# ===========================================================================
# FIGURE 5: Component Ablation Study (Strictly Measured from Exp 3)
# ===========================================================================
def make_figure_5(out_dir: Path, log_dir: Path = Path(".")):
    e3_json = log_dir / "outputs_exp3/table4_ablation_and_fig3_results.json"
    e3 = _require_json(e3_json)
    c10_abl = _require_nonempty(e3, "table4_cifar10", e3_json)
    fm_abl = _require_nonempty(e3, "table4_fmnist", e3_json)

    variants = list(c10_abl.keys())
    if not variants:
        raise ValueError(f"No ablation variants recorded in {e3_json}.")

    x = np.arange(len(variants))
    bw = 0.35

    cifar_acc = [float(c10_abl[v]["acc"]) for v in variants]
    cifar_time = [float(c10_abl[v]["time_s"]) for v in variants]
    fmnist_acc = [float(fm_abl[v]["acc_mean"]) if v in fm_abl else np.nan for v in variants]
    fmnist_std = [float(fm_abl[v].get("acc_std", 0.0)) if v in fm_abl else 0.0 for v in variants]
    fmnist_time = [float(fm_abl[v]["time_s"]) if v in fm_abl else np.nan for v in variants]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))

    ax1.bar(
        x - bw / 2, cifar_acc, bw, color=COLORS["TITAN"], edgecolor="black", linewidth=0.6,
        label="CIFAR-10 (ResNet-18)", alpha=0.9,
    )
    ax1.bar(
        x + bw / 2, fmnist_acc, bw, yerr=fmnist_std, capsize=3.5, color=COLORS["AdamW"],
        edgecolor="black", linewidth=0.6, label="Fashion-MNIST (LeNet-5)", alpha=0.85,
    )
    ax1.set_title("(a) Component-Wise Ablation Study (Measured)", pad=8)
    ax1.set_xlabel("Ablation Variant")
    ax1.set_ylabel("Top-1 Test Accuracy (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([v.replace(" ", "\n") for v in variants], fontsize=8.0)
    valid_accs = [a for a in cifar_acc + fmnist_acc if not np.isnan(a)]
    if valid_accs:
        ax1.set_ylim(max(0.0, min(valid_accs) - 2.0), min(100.0, max(valid_accs) + 2.0))
    ax1.legend(loc="lower right", framealpha=0.92, fontsize=8.0)

    ax2.bar(
        x - bw / 2, cifar_time, bw, color=COLORS["Muon"], edgecolor="black", linewidth=0.6,
        label="CIFAR-10 (s/epoch)", alpha=0.9,
    )
    ax2.bar(
        x + bw / 2, fmnist_time, bw, color=COLORS["Adam"], edgecolor="black", linewidth=0.6,
        label="Fashion-MNIST (s/epoch)", alpha=0.85,
    )
    ax2.set_title("(b) Per-Epoch Wall-Clock Runtime Across Variants", pad=8)
    ax2.set_xlabel("Ablation Variant")
    ax2.set_ylabel("Wall-Clock Time / Epoch (s)")
    ax2.set_xticks(x)
    ax2.set_xticklabels([v.replace(" ", "\n") for v in variants], fontsize=8.0)
    valid_times = [t for t in cifar_time + fmnist_time if not np.isnan(t)]
    if valid_times:
        ax2.set_ylim(0.0, max(valid_times) * 1.24)
    ax2.legend(loc="upper right", framealpha=0.92, fontsize=8.0)

    fig.tight_layout()
    save_publication_figure(fig, out_dir / "fig5_component_ablation")


# ===========================================================================
# FIGURE 6: WikiText-2 Validation Perplexity (Strictly Measured from Exp 5)
# ===========================================================================
def make_figure_6(out_dir: Path, log_dir: Path = Path(".")):
    e5_json = log_dir / "outputs_exp5/cross_arch_and_wikitext2_results.json"
    e5 = _require_json(e5_json)
    ppl_curves = _require_nonempty(e5, "wikitext2_ppl_curves", e5_json)
    if not any(len(v) > 0 for v in ppl_curves.values()):
        raise ValueError(f"No WikiText-2 validation perplexity curves found in {e5_json}.")

    fig, ax = plt.subplots(1, 1, figsize=(6.0, 4.2))
    for opt_k, col, ls in [
        ("titan", COLORS["TITAN"], "-"),
        ("muon_adamw", COLORS["MUON_ADAMW"], "-."),
        ("muon", COLORS["Muon"], "--"),
        ("adamw", COLORS["AdamW"], ":"),
    ]:
        curve = ppl_curves.get(opt_k, [])
        if curve:
            ax.plot(
                np.arange(1, len(curve) + 1),
                curve,
                color=col,
                linestyle=ls,
                linewidth=(2.4 if opt_k == "titan" else 1.8),
                label=f"{opt_k.upper()} (Final Val PPL={curve[-1]:.2f})",
            )

    ax.set_title("WikiText-2 Causal Transformer Validation Perplexity", pad=8)
    ax.set_xlabel("Training Epoch")
    ax.set_ylabel("Validation Perplexity (Log Scale)")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(mticker.ScalarFormatter())
    ax.legend(loc="upper right", framealpha=0.92, fontsize=8.5)
    fig.tight_layout()
    save_publication_figure(fig, out_dir / "fig6_wikitext2_perplexity")


def generate_all_tpami_figures(output_dir: Path, log_dir: Path = Path(".")):
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n{'=' * 70}")
    print("  GENERATING IEEE TPAMI FIGURES STRICTLY FROM MEASURED JSON LOGS")
    print(f"  Target: {output_dir.resolve()}")
    print(f"{'=' * 70}\n", flush=True)

    configure_tpami_style()
    make_figure_1(output_dir, log_dir)
    make_figure_2(output_dir, log_dir)
    make_figure_3(output_dir, log_dir)
    make_figure_4(output_dir, log_dir)
    make_figure_5(output_dir, log_dir)
    make_figure_6(output_dir, log_dir)

    print(f"\n[Done] Publication figures generated in: {output_dir.resolve()}\n", flush=True)


if __name__ == "__main__":
    generate_all_tpami_figures(Path("./titan_tpami_figures"))
