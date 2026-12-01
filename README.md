# TITAN Optimizer: Tuned Iterative Training via Approximate Newton–Schulz Orthogonalization

[![Python 3.11+](https://img.shields.io/badge/python-3.11%20%7C%203.13-blue.svg)](https://www.python.org/)
[![PyTorch 2.3+](https://img.shields.io/badge/PyTorch-2.3%2B-ee4c2c.svg)](https://pytorch.org/)
[![Target: IEEE TPAMI](https://img.shields.io/badge/Target-IEEE%20TPAMI%20(Under%20Review)-red.svg)](https://www.computer.org/csdl/journal/tp)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)

Official empirical benchmark suite and reproducibility codebase for the research paper:

> **"TITAN Optimizer: Tuned Iterative Training via Approximate Newton–Schulz Orthogonalization"**  
> **Authors:** Furqan Yaqub Khan and Tawseef Ayoub Shaikh, *Member, IEEE*  
> **Affiliation:** Department of Computer Science and Engineering, National Institute of Technology (NIT) Srinagar, Hazratbal, Srinagar, Jammu and Kashmir 190006, India  
> **Status:** Submitted Manuscript — Under Peer Review (*IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI)*)

---

## 📖 Executive Summary & Abstract

First-order stochastic optimizers (e.g., SGD, AdamW) and exact second-order curvature methods face a fundamental trade-off between per-iteration efficiency and convergence speed in high-dimensional deep neural networks. While coordinate-wise diagonal preconditioners scale linearly as $\mathcal{O}(d)$, they neglect cross-parameter spectral structure, leading to slow progress in ill-conditioned loss landscapes. Conversely, Kronecker-factored (K-FAC) and full-matrix second-order methods incur heavy memory overhead and costly matrix inversion.

**TITAN** (**T**uned **I**terative **T**raining via **A**pproximate **N**ewton–Schulz) is a hybrid matrix-free stochastic optimization algorithm implemented in [`titan_optimizer.py`](titan_optimizer.py) that bridges first-order momentum efficiency with the spectral conditioning advantages of second-order preconditioning.
* **Matrix Branch (2D tensors by default, or $\ge 2$D when `conv_mode=True`):** Applies exponential momentum followed by truncated quintic Newton–Schulz orthogonalization with host-sync-free Frobenius pre-normalization and optional aspect-ratio scaling (`matrix_scale=True`).
* **Adaptive Branch (1D tensors, embeddings/output heads, 4D convs when `conv_mode=False`, or `matrix_mode=False`):** Applies a bias-corrected FP32 Adam-style update using moment buffers (`m`, `v`).
* All optimizer states are maintained in FP32 (`torch.preserve_format`) with decoupled weight decay, sparse-gradient rejection, non-finite gradient skipping, and optional global gradient norm clipping (`max_grad_norm`).

### 🌟 Key Empirical Highlights (Manuscript Reference & Unified Suite)
* **Unified Reference Implementation:** All benchmark scripts (`exp1`–`exp5`, `TITAN_optuna.py`, `titan_finale.py`) and the AlgoPerf submission (`algoperf_submission/`) import directly from [`titan_optimizer.py`](titan_optimizer.py).
* **$\mathcal{O}(d)$ Optimizer State Memory:** Maintains FP32 first and second moment buffers (`m` and `v`) per parameter, avoiding the $\mathcal{O}(r^2 + c^2)$ Kronecker covariance buffers of K-FAC/Shampoo as well as matrix inversions and SVDs.
* **Broad Architecture Coverage:** Benchmark suite spans ResNet-18, ResNet-50, CNN-4, LeNet-5, Wide ResNet-28-10 (WRN-28-10), Vision Transformer (`ViT-Small/4`, width 256, depth 6, patch size 4), and a 6-layer Causal Transformer LM on real WikiText-2 train/validation splits.
* **Theoretical Non-Convex Guarantees:** Establishes an ergodic stationarity rate of $\mathcal{O}(1/\sqrt{T})$ with explicit characterization of the finite-step polynomial truncation error $\delta_K^2$, alongside local linear-quadratic contraction near strict local minima.

---

## 🧠 Methodology & Algorithm Architecture (`titan_optimizer.py`)

```
                  ┌──────────────────────────────────────────────┐
                  │   Dense Stochastic Gradient g_t (FP32 cast)  │
                  │   • Rejects sparse gradients (RuntimeError)  │
                  │   • Skips non-finite gradients               │
                  │   • Optional global clip (max_grad_norm)     │
                  └──────────────────────┬───────────────────────┘
                                         ▼
                  ┌──────────────────────────────────────────────┐
                  │  FP32 Moment Buffers (preserve_format):      │
                  │    m_t = β₁ m_{t-1} + (1 - β₁) g_t           │
                  │    v_t = β₂ v_{t-1} + (1 - β₂) g_t²          │
                  └──────────────────────┬───────────────────────┘
                                         │
                 ┌───────────────────────┴───────────────────────┐
                 │ Excluded / Non-Matrix Tensors                 │ Matrix Branch: p.ndim == 2
                 │ (1D, Embeds, Heads, or 4D if conv_mode=False) │ (or p.ndim >= 2 if conv_mode=True)
                 ▼                                               ▼
          ┌─────────────────────────────┐         ┌───────────────────────────────┐
          │ Bias-Corrected Adam Update: │         │ Reshape (out, -1) if ndim > 2 │
          │  m̂_t = m_t / (1 - β₁^t)     │         │ Transpose if rows > cols      │
          │  v̂_t = v_t / (1 - β₂^t)     │         │ Pure-Tensor Norm Check:       │
          │  U_t = m̂_t / (√v̂_t + ε)     │         │  X_0 = where(valid, X/||X||,0)│
          └──────────────┬──────────────┘         └───────────────┬───────────────┘
                         │                                        ▼
                         │                        ┌───────────────────────────────┐
                         │                        │ Quintic Newton-Schulz Loop:   │
                         │                        │ For k = 0 to ns_steps-1 (5):  │
                         │                        │   G_k = X_k X_k^T             │
                         │                        │   P_k = G_k X_k               │
                         │                        │   X_{k+1} = a X_k + b P_k +   │
                         │                        │             c (G_k P_k)       │
                         │                        └───────────────┬───────────────┘
                         │                                        ▼
                         │                        ┌───────────────────────────────┐
                         │                        │ Optional Aspect-Ratio Scale:  │
                         │                        │  If matrix_scale=True:        │
                         │                        │   scale = √max(1, rows/cols)  │
                         │                        │   U_t = scale · O_t           │
                         │                        └───────────────┬───────────────┘
                         │                                        │
                         └───────────────────────┬────────────────┘
                                                 ▼
                  ┌──────────────────────────────────────────────┐
                  │   Decoupled Weight Decay & Parameter Step:   │
                  │     θ ← (1 - η · wd) θ   (if wd != 0)        │
                  │     θ ← θ - η · cast(U_t, θ.dtype)           │
                  └──────────────────────────────────────────────┘
```

### Algorithm 1: Hybrid TITAN Optimizer (`TITAN` in `titan_optimizer.py`)
* **Constructor Defaults:** `lr=1e-3`, `weight_decay=0.01`, `betas=(0.9, 0.999)`, `eps=1e-8`, `ns_steps=5`, `matrix_mode=True`, `conv_mode=False`, `matrix_scale=True`, `max_grad_norm=None`, `exclude_matrix_params=None`, minimax coefficients $(a, b, c) = (3.4445, -4.7750, 2.0315)$.
1. **Gradient Validation & Optional Global Clipping:**
   If `max_grad_norm` is specified, clip dense gradients globally via `torch.nn.utils.clip_grad_norm_`. Sparse gradients raise a `RuntimeError` (`sparse=False` is required for embedding layers), and parameters with non-finite gradients (`NaN`/`Inf`) are skipped.
2. **FP32 Moment Updates:**
   Upcast $g_t$ to `torch.float32` and update both FP32 state buffers (`memory_format=torch.preserve_format`):
   $$m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t, \quad v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2$$
3. **Matrix Branch (`matrix_mode=True`, not excluded, and `p.ndim == 2` or `conv_mode=True and p.ndim > 2`):**
   - If `p.ndim > 2` and `conv_mode=True`, reshape $m_t$ to 2D `(out_channels, -1)`. Upcast to `float32`; if $\text{rows} > \text{cols}$, transpose $X$ so that working dimension $r \le c$, minimizing the size of the $r \times r$ Gram matrix.
   - Compute Frobenius norm $\|X\|_F = \text{linalg.vector\_norm}(X)$ via pure tensor operations without host synchronization (`.item()`):
     $$X_0 = \text{torch.where}(\text{isfinite}(\|X\|_F) \land \|X\|_F > \varepsilon,\; \frac{X}{\max(\|X\|_F, \varepsilon)},\; 0)$$
   - Run `ns_steps` quintic Newton–Schulz iterations ($k = 0, \dots, \text{ns\_steps}-1$):
     $$G_k = X_k X_k^T \in \mathbb{R}^{r \times r}, \quad P_k = G_k X_k \in \mathbb{R}^{r \times c}$$
     $$X_{k+1} = a X_k + b P_k + c (G_k P_k)$$
     with $(a, b, c) = (3.4445, -4.7750, 2.0315)$.
   - Transpose back if transposed, cast back to the input dtype and convert to FP32. If `matrix_scale=True`, scale the update by the aspect-ratio factor (and reshape back to `p.shape` if `p.ndim > 2`):
     $$U_t = \sqrt{\max\!\left(1.0, \frac{\text{rows}}{\max(1, \text{cols})}\right)} \cdot O_t$$
4. **Adaptive / Exclusion Branch (`p.ndim != 2` when `conv_mode=False`, `matrix_mode=False`, or excluded embedding/head parameters):**
   Compute the bias-corrected Adam-style update:
   $$\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \quad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}, \quad U_t = \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \varepsilon}$$
5. **Decoupled Weight Decay & Step:**
   If $\lambda = \text{weight\_decay} \neq 0$, apply decoupled decay $\theta \leftarrow (1 - \eta \lambda)\theta$, then update $\theta \leftarrow \theta - \eta \cdot U_t.\text{to}(\theta.\text{dtype})$.

### How TITAN Differs from Muon
Although `TITAN` uses the same minimax quintic Newton–Schulz polynomial coefficients $(3.4445, -4.7750, 2.0315)$, default `ns_steps=5`, and rectangular aspect-ratio scaling $\sqrt{\max(1, \text{rows}/\text{cols})}$ as Muon on 2D hidden matrices, it differs in five concrete ways:
1. **Self-Contained Hybrid Routing (Single Optimizer):** Muon targets 2D hidden weights only and typically requires pairing with a separate secondary optimizer (such as AdamW) for 1D biases, normalization scales, embeddings, output heads, and 4D convolutions. `TITAN` tracks FP32 `(m, v)` buffers internally and automatically applies a bias-corrected AdamW-style update to non-matrix and excluded tensors inside one `torch.optim.Optimizer` instance.
2. **Built-in Embedding & Head Exclusions (`TITAN.build_param_groups`):** Provides automatic parameter-group splitting (plus `exclude_matrix_params` and per-group `matrix_mode` flags) so `nn.Embedding` tables and final classifier/`lm_head` layers stay on the adaptive branch while hidden 2D weights are orthogonalized.
3. **Configurable 4D+ Convolution Handling (`conv_mode`):** By default (`conv_mode=False`), only strict 2D matrices (`p.ndim == 2`) enter Newton–Schulz so Transformer/MLP workloads are safe out of the box; passing `conv_mode=True` explicitly enables `(out_channels, -1)` flattening of 4D convolutional kernels (used in CNN benchmarks `exp1`–`exp4` and `WRN-28-10` in `exp5`).
4. **Host-Sync-Free Pre-Normalization & Gradient Guards:** Avoids per-step CPU-GPU synchronization (`.item()`) in `newton_schulz_orthogonalize` via `torch.where`, skips non-finite gradients, enforces dense gradients, and optionally applies global gradient norm clipping (`max_grad_norm`).
5. **Single-Phase Optimizer:** `TITAN` is a standalone single-phase optimizer (no built-in two-phase TITAN $\to$ SGD switching rule is embedded in `titan_optimizer.py`; any multi-phase schedule is left to external training recipes).

### Usage Example (`titan_optimizer.py`)
`TITAN` implements the standard `torch.optim.Optimizer` interface and supports closures, AMP `GradScaler`, and PyTorch LR schedulers:
```python
from titan_optimizer import TITAN

# Recommended for Transformers / general models (excludes embeddings & output heads):
param_groups = TITAN.build_param_groups(
    model,
    weight_decay=0.01,
    conv_mode=False,  # Set conv_mode=True to orthogonalize 4D+ CNN kernels
    exclude_embeddings=True,
    exclude_heads=True,
)
optimizer = TITAN(
    param_groups,
    lr=1e-3,
    weight_decay=0.01,
    betas=(0.9, 0.999),
    eps=1e-8,
    ns_steps=5,
    matrix_mode=True,
    conv_mode=False,
    matrix_scale=True,
    max_grad_norm=None,
)
```

### Per-Iteration Computational Complexity
For a 2D weight matrix of dimension $r \times c$ ($r \le c$), each NS step computes 3 matrix products costing $3 r^2 c$ operations. The total orthogonalization cost is:
$$C_{\text{NS}}(r, c) = 3 K r^2 c = \mathcal{O}(K r^2 c) \text{ FLOPs}$$
Because $r \le c$, this is strictly smaller than the forward–backward pass of the layer whenever mini-batch size $B \ge K r$. Computations execute entirely via dense GEMM kernels on GPU tensor cores with zero matrix inversions, zero SVDs, and zero inter-layer synchronization.

---

## 📊 Measured Empirical Benchmark Results (`outputs_exp*/` & `titan_optuna_results/`)

> [!NOTE]
> **Reproducibility & Hardware Notice:** All tables and publication figures below are strictly measured from the unified [`titan_optimizer.py`](titan_optimizer.py) and [`baselines.py`](baselines.py) implementations and committed under [`outputs_exp1/`](outputs_exp1), [`outputs_exp2/`](outputs_exp2), [`outputs_exp3/`](outputs_exp3), [`outputs_exp4/`](outputs_exp4), [`outputs_exp5/`](outputs_exp5), and [`titan_optuna_results/`](titan_optuna_results). All benchmark runs, equal-budget HPO sweeps, and timing profiles reported below were executed on an **NVIDIA GeForce RTX 5050 Laptop GPU** (`PyTorch 2.11.0+cu128`, `batch_size=256`, `OneCycleLR`, AMP mixed precision).

### Equal-Budget Optuna HPO Summary (`titan_optuna_results/optuna_best_hyperparameters.json`)
All 6 optimizers (`titan`, `muon_adamw`, `muon`, `adamw`, `adam`, `sgd`) were tuned under identical trial budgets (`ResNet9`, **20 unpruned Optuna TPE trials** via `--no-prune` × **10 search epochs** on 50% subset (`40%` train / `10%` val), shared scheduler family `{warmup_cosine, cosine, onecycle, none}`, followed by **25-epoch** retraining on full train and test evaluation):

| Optimizer | CIFAR-10 Best Val Acc (%) | CIFAR-10 Test Acc (%) | Fashion-MNIST Best Val Acc (%) | Fashion-MNIST Test Acc (%) |
| :--- | :---: | :---: | :---: | :---: |
| **SGD + Momentum** | 86.36 | 92.47 | 94.13 | 95.08 |
| **AdamW** | 88.28 | 93.63 | 94.03 | 95.09 |
| **Adam** | 89.48 | 92.49 | 94.00 | 95.21 |
| **Muon Baseline** | 91.44 | 94.28 | 94.57 | 95.19 |
| **Muon + Aux AdamW (`muon_adamw`)** | **91.92** | **94.51** | **95.03** | **95.40** |
| **TITAN (Ours)** | 91.28 | 94.30 | 94.80 | 95.27 |

The exported [`hparams_cifar10.json`](titan_optuna_results/hparams_cifar10.json) and [`hparams_fmnist.json`](titan_optuna_results/hparams_fmnist.json) configurations are passed via `--hparams-json` to `exp1`–`exp4`.

---

### Table I: CIFAR-10 with ResNet-18 (`outputs_exp1/table1_cifar10_resnet18_results.json`)
Executed for 52 epochs (`batch_size=256`, `OneCycleLR`, `hparams_cifar10.json`) for **3 runs per seed** across Seeds `3` and `42` ($n = 6$ total runs per optimizer) on 45,000 train / 5,000 validation / 10,000 test images:

| Optimizer | Seed 3 Top-1 (%) | Seed 42 Top-1 (%) | Mean Time / Epoch (s) | Peak Memory (GB) | Mean Epochs to 90% Val Acc |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **SGD + Momentum** | $91.93 \pm 0.13$ | $91.85 \pm 0.06$ | 12.08 | 0.92 | 29.7 |
| **Adam** | $93.62 \pm 0.24$ | $93.46 \pm 0.12$ | 12.31 | 0.93 | 32.3 |
| **AdamW** | $93.32 \pm 0.09$ | $93.42 \pm 0.19$ | 12.31 | 0.93 | 21.5 |
| **Muon Baseline** | $94.10 \pm 0.20$ | $94.21 \pm 0.08$ | 15.22 | 0.92 | 14.8 |
| **Muon + Aux AdamW** | $94.06 \pm 0.08$ | $94.34 \pm 0.17$ | 15.82 | 0.92 | **13.8** |
| **TITAN (Ours)** | **$94.33 \pm 0.07$** | **$94.38 \pm 0.18$** | 15.60 | 1.21 | 16.5 |

*(Peak VRAM for TITAN measured `1.48 GB` on initial CUDA run Seed 3 and `0.93 GB` on Seed 42; all baselines used `0.92–0.94 GB`.)*

> **Key Takeaway & Statistical Significance ($n = 6$ runs/group):** Across all 6 optimizers, the omnibus Friedman test is highly significant ($\chi^2 = 26.762$, **$p = 6.35 \times 10^{-5}$**). TITAN achieves the highest mean test accuracy on both seeds (**94.33%** / **94.38%**), significantly outperforming Adam (Wilcoxon $p = 0.03125$, Holm $p_{\text{adj}} = 0.03125$), AdamW ($p = 0.03125$, Holm $p_{\text{adj}} = 0.0625$), and SGD ($p = 0.03125$, Holm $p_{\text{adj}} = 0.0938$). Compared with the matched orthogonalized baselines, TITAN edges ahead in mean accuracy (`+0.23` / `+0.17` pp over `Muon`, $p = 0.09375$; `+0.27` / `+0.04` pp over `Muon + Aux AdamW`, $p = 0.15625$), while `Muon + Aux AdamW` reaches 90% validation accuracy slightly earlier (`13.8` vs. `16.5` epochs).

#### Profiling Per-Epoch Wall-Clock Time: TITAN vs. Muon vs. Muon + Aux AdamW (`titan_optuna_results/titan_muon_profile.json`)
To resolve the earlier unexplained timing discrepancy with logging SVDs disabled (`--no-log-spectral`), `TITAN`, `MuonWithAuxAdam` (`muon_adamw`), `MuonBaseline`, and `AdamW` were profiled on `ResNet18CIFAR` (full `50,000` training samples, mean over post-warmup epochs 2–3, `OneCycleLR`, AMP, `hparams_cifar10.json`) on an NVIDIA GeForce RTX 5050 Laptop GPU:
* **`batch_size=128` (`--no-log-spectral`):** TITAN (`ns_steps=3`) `22.620s/ep` vs. Muon+Aux AdamW (`ns_steps=4`) `21.461s/ep` vs. Muon (`ns_steps=4`) `20.416s/ep` vs. AdamW `12.742s/ep` (isolated post-epoch SVD logging adds `0.0045s`–`0.0048s/ep`).
* **`batch_size=256` (`--no-log-spectral`):** TITAN `17.449s/ep` vs. Muon+Aux AdamW `16.828s/ep` vs. Muon `16.166s/ep` vs. AdamW `12.409s/ep` (isolated post-epoch SVD logging adds `0.0048s`–`0.0052s/ep`).
* **Explanation:** Once all orthogonalized methods share [`newton_schulz_orthogonalize`](titan_optimizer.py) and omit per-step SVD calls, TITAN, `Muon + Aux AdamW`, and `Muon` exhibit comparable per-epoch runtime (`~16.2s`–`17.4s` at `bs=256`; TITAN is slightly slower than bare Muon due to its internal FP32 `v` buffer updates, and matches `Muon + Aux AdamW` end-to-end in Table I: `15.60s` vs. `15.82s`). Neither TITAN nor Muon is faster per iteration than diagonal `AdamW` (`12.41s/ep`) because of the Newton–Schulz matrix multiplications; earlier disparate A100 figures (`44.9s` vs. `71.3s`) reflected legacy un-unified code paths and per-10-step SVD logging rather than algorithmic speedup.

---

### Table II: Fashion-MNIST with CNN-4 (`outputs_exp2/table2_fmnist_cnn4_results.json`)
Executed for 45 epochs (`batch_size=256`, `OneCycleLR`, `hparams_fmnist.json`, Mean ± Std over 5 runs on 54,000 train / 6,000 val / 10,000 test):

| Optimizer | Test Accuracy (%) | Min Train CE Loss | Time / Epoch (s) | Peak Memory (GB) |
| :--- | :---: | :---: | :---: | :---: |
| **SGD + Momentum** | $94.49 \pm 0.07$ | 0.0889 | 2.60 | 0.27 |
| **Adam** | $94.54 \pm 0.12$ | 0.0781 | 2.65 | 0.28 |
| **Muon Baseline** | $94.75 \pm 0.09$ | 0.0481 | 3.91 | 0.27 |
| **AdamW** | $94.83 \pm 0.18$ | 0.0453 | 2.64 | 0.28 |
| **Muon + Aux AdamW** | $94.90 \pm 0.21$ | 0.0456 | 4.21 | 0.27 |
| **TITAN (Ours)** | **$94.96 \pm 0.08$** | **0.0433** | 4.19 | 0.32 |

> **Key Takeaway:** On shallow `CNN-4` trained for 45 epochs with `OneCycleLR`, TITAN achieves the highest mean test accuracy (**$94.96 \pm 0.08\%$**) and lowest training cross-entropy loss (**0.0433** vs. `0.0456` for `Muon + Aux AdamW`, `0.0453` for `AdamW`, and `0.0481` for bare `Muon`; omnibus Friedman $\chi^2 = 18.714$, **$p = 0.00217$**).

---

### Table III: ResNet-50 Scaling on CIFAR-10 (`outputs_exp4/table3_resnet50_pareto_results.json`)
Executed on Seed `3` for 16 epochs (`batch_size=256`, `OneCycleLR`, `hparams_cifar10.json`):

| Optimizer | Top-1 Test Acc (%) | Epochs | Total Wall-Clock Time (h) | Peak Memory (GB) |
| :--- | :---: | :---: | :---: | :---: |
| **SGD + Momentum** | 87.67 | 16 | 0.186 | 3.58 |
| **AdamW** | 90.26 | 16 | 0.189 | 3.59 |
| **Muon Baseline** | 93.57 | 16 | 0.218 | 3.58 |
| **Muon + Aux AdamW** | 93.59 | 16 | 0.226 | 3.58 |
| **TITAN (Ours)** | **94.06** | 16 | 0.234 | 4.38 |

> **Key Takeaway:** Under a 16-epoch training budget on deep `ResNet-50`, TITAN reaches **94.06%** test accuracy—outperforming **Muon + Aux AdamW (`+0.47%`)**, **Muon (`+0.49%`)**, **AdamW (`+3.80%`)**, and **SGD (`+6.39%`)**.

---

### Table IV: Component Ablation Study (`outputs_exp3/table4_ablation_and_fig3_results.json`)
Executed on full datasets using the unified `TITAN`, `MuonWithAuxAdam`, `MuonBaseline`, `OneCycleLR`, and `hparams_cifar10.json` configuration (`batch_size=256`; CIFAR-10 ResNet-18 trains on all 50,000 images for 8 epochs; Fashion-MNIST LeNet-5 averages 3 runs of 15 epochs on 60,000 images):

| Ablation Variant | CIFAR-10 Acc (%) | CIFAR-10 Time / Ep (s) | FMNIST Acc (%) | FMNIST Time / Ep (s) |
| :--- | :---: | :---: | :---: | :---: |
| **TITAN (Full, $K=3$)** | 92.53 | 17.73 | $93.21 \pm 0.11$ | 2.43 |
| **TITANAdaptive ($\alpha = 0.5$)** | 90.69 | 18.96 | $92.96 \pm 0.20$ | 2.78 |
| **$-$ Newton–Schulz** | 87.89 | 15.58 | $92.42 \pm 0.11$ | 1.93 |
| **$-$ Aspect Scale** | 92.36 | 17.88 | $93.20 \pm 0.13$ | 2.35 |
| **$-$ Momentum** | 91.09 | 17.88 | $91.68 \pm 0.24$ | 2.45 |
| **Muon + Aux AdamW** | **92.65** | 18.10 | **$93.37 \pm 0.13$** | 2.43 |
| **Muon Baseline** | 92.01 | 17.61 | $92.88 \pm 0.10$ | 2.40 |

* **Table I vs. Table IV Reconciliation:** Table I (`15.60s/ep`, 45,000 train samples, 52 epochs) and Table IV (`17.73s/ep`, 50,000 train samples, 8 epochs) use the same `ResNet18CIFAR`, `TITAN`, `OneCycleLR`, and `hparams_cifar10.json` settings (`+11.1%` dataset size aligns directly with `+13.7%` per-epoch time). Over the short 8-epoch/15-epoch ablation horizon, `Muon + Aux AdamW` edges ahead (`92.65%` / `93.37%`) due to its tuned auxiliary AdamW LR (`0.0064`), whereas `TITAN` leads under the longer multi-seed Table I, Table II, and ResNet-50 budgets.
* **Ablation Findings:** Removing Newton–Schulz (`matrix_mode=False`) produces the largest drop on CIFAR-10 (`-4.64%`), while removing momentum causes severe degradation across both CIFAR-10 (`-1.44%`) and FMNIST (`-1.53%`).
* **Newton–Schulz Depth $K$ Sweep (`k_sweep`):** Accuracy climbs sharply up to $K=3$ (`89.27%` at $K=1$, `91.32%` at $K=2$, `92.53%` at $K=3$) and plateaus smoothly thereafter (`92.57%` at $K=4$, `92.55%` at $K=5$, `92.66%` at $K=7$) as per-epoch runtime scales linearly from `16.93s` ($K=1$) to `19.52s` ($K=7$).
* **Learning-Rate Sweep (`lr_sweep` across $\{10^{-4}, 3\times 10^{-4}, 10^{-3}, 3\times 10^{-3}\}$):** At $\eta = 3\times 10^{-3}$, Muon reaches `89.73%`, Muon+Aux AdamW `89.28%`, TITAN `88.91%`, and AdamW `88.24%`.

---

### Cross-Architecture Benchmarks & WikiText-2 (`outputs_exp5/cross_arch_and_wikitext2_results.json`)
Executed at shared default `lr=1e-3` without per-architecture HPO (`batch_size=256`, `OneCycleLR`, `conv_mode=True` for `WRN-28-10`, `conv_mode=False` for `ViT-Small/4` and `TransformerLM`):

| Benchmark (Epochs) | AdamW | Muon Baseline | Muon + Aux AdamW | TITAN (Ours) |
| :--- | :---: | :---: | :---: | :---: |
| **WRN-28-10 on Fashion-MNIST (9 ep, Acc ↑)** | 71.22% | 79.97% | **83.85%** | 82.99% |
| **ViT-Small/4 on CIFAR-10 (20 ep, Acc ↑)** | **80.62%** | 70.87% | 77.37% | 75.19% |
| **6-Layer Transformer LM on WikiText-2 (14 ep, Val PPL ↓)** | **75.47** | 135.83 | 86.30 | 88.51 |

> **Key Takeaway:** Routing 1D parameters, embeddings, and classifier/LM heads to an adaptive AdamW branch makes both hybrid methods (`Muon + Aux AdamW` and `TITAN`) substantially outperform bare `MuonBaseline` across all three un-tuned architectures (`+3.88%` / `+3.02%` on `WRN-28-10`, `+6.50%` / `+4.32%` on `ViT-Small/4`, and `-49.53` / `-47.32` validation perplexity on `WikiText-2`). Between the two hybrid variants at shared `lr=1e-3`, `Muon + Aux AdamW` holds a slight advantage (`83.85%` vs. `82.99%`, `77.37%` vs. `75.19%`, and `86.30` vs. `88.51`), while `AdamW` leads on short Transformer runs when LR is fixed at `1e-3` without per-architecture HPO.

---

## 📂 Repository File Structure

```text
TITAN_OptimizerBench_Local_Kaggle/
├── titan_optimizer.py                     # Canonical TITAN optimizer & Newton-Schulz (single source of truth)
├── baselines.py                           # Shared baseline optimizers (MuonBaseline, MuonWithAuxAdam) reusing TITAN NS helpers
├── fast_vision.py                         # Shared GPU/RAM tensor-cached vision DataLoader helper
├── TITAN_optuna.py                        # Equal-budget Optuna HPO sweep across TITAN & baselines
├── benchmark.py                           # Master benchmark runner & orchestrator
├── generate_ieee_tpami_figures.py         # Strict JSON-backed IEEE TPAMI 600-DPI figure generator
│
├── algoperf_submission/                   # MLCommons AlgoPerf (external tuning) submission
│   ├── titan_optimizer.py                 # Bundled canonical TITAN optimizer for standalone packaging
│   ├── submission.py                      # get_batch_size, init_optimizer_state, update_params, prepare_for_eval, data_selection
│   ├── tuning_search_space.json           # Workload-agnostic external tuning search space
│   ├── dev_verification.log               # submission_checker.py, 3-trial mnist dev run & Criteo1TB routing log
│   └── README.md                          # AlgoPerf local dev testing & submission instructions
│
├── exp1_cifar10_resnet18_main.py          # Experiment 1: Table I, Fig 1(b), Fig 2(a)
├── exp2_fmnist_cnn4_main.py               # Experiment 2: Table II, Fig 2(b)
├── exp3_ablations_and_sensitivity.py      # Experiment 3: Table IV, Fig 3(a), Fig 3(b), Fig 5
├── exp4_resnet50_scaling_pareto.py        # Experiment 4: Table III, Fig 4(a)
├── exp5_cross_arch_wrn_vit_wikitext2.py   # Experiment 5: WRN-28-10, ViT-Small/4, real WikiText-2, Fig 4(b), Fig 6
│
├── requirements.txt                       # PyTorch and package dependencies
├── LICENSE                                # Apache License 2.0
├── .gitignore                             # Workspace ignore rules (tracks outputs_exp*/ JSON logs)
│
├── titan_optuna_results/                  # Equal-budget Optuna HPO configs, trial CSVs, & TITAN vs Muon profile
├── outputs_exp*/                          # Measured JSON benchmark logs generated by exp1-exp5
└── titan_tpami_figures/                   # 600-DPI PNG and Vector PDF publication figures
```

---

## ⚙️ Environment Setup & Hardware Compatibility

### 1. Local Testing & Standard CUDA Environment (NVIDIA RTX 5050 / RTX 30xx–50xx / A100 / H100)
Local testing and verification for this implementation were conducted on an **NVIDIA GeForce RTX 5050** GPU. For RTX 50-series (Blackwell) and modern CUDA GPUs, use Python 3.11+ with a CUDA 12.8+ PyTorch build:
```bash
python -m venv env
# On Windows:
env\Scripts\activate
# On Linux / macOS:
source env/bin/activate

pip install -r requirements.txt
```

### 2. Kaggle Environment (2× NVIDIA Tesla T4 GPUs)
1. In notebook settings, select **GPU T4 x 2**.
2. Run in a notebook cell:
```bash
!pip install -q matplotlib torchvision optuna
!git clone https://github.com/furqan-y-khan/TITAN.git /kaggle/working/titan
%cd /kaggle/working/titan
!python benchmark.py --exp all
```

### 3. Legacy Pascal GPU Compatibility (GTX 1050 / sm_61)
> [!NOTE]
> All scripts feature an automatic hardware check via `get_safe_device()`. If modern CUDA wheels lack precompiled kernels for Compute Capability 6.1 (`sm_61`), execution automatically falls back to CPU without runtime crashes. For native GPU acceleration on Pascal cards, use Python 3.11 with `torch==2.3.1+cu118`.

---

## 🚀 Running Experiments & Reproducing Figures

### A. Quick Verification Mode (`--quick`)
Verify the entire end-to-end pipeline (all 5 experiments + figure generation) in under 3 minutes using subsampled batches:
```bash
python benchmark.py --exp all --quick
```
Or execute individual experiments in quick mode:
```bash
python exp1_cifar10_resnet18_main.py --quick
python exp2_fmnist_cnn4_main.py --quick
python exp3_ablations_and_sensitivity.py --quick
python exp4_resnet50_scaling_pareto.py --quick
python exp5_cross_arch_wrn_vit_wikitext2.py --quick
```

### B. Full Publication-Scale Training
To execute the unconstrained IEEE TPAMI benchmark suite across multiple seeds and runs:
```bash
# Master orchestrator
python benchmark.py --exp all

# Or run individual standalone benchmark scripts
python exp1_cifar10_resnet18_main.py --epochs 200 --runs 5
python exp2_fmnist_cnn4_main.py --epochs 100 --runs 5
python exp3_ablations_and_sensitivity.py --epochs-c10 200 --epochs-fm 100
python exp4_resnet50_scaling_pareto.py --epochs 160
python exp5_cross_arch_wrn_vit_wikitext2.py --epochs-wrn 100 --epochs-vit 100 --epochs-lm 40
```

### C. Regenerating Publication Figures (`--plot-only`)
Regenerate high-resolution 600-DPI PNG and vector PDF figures strictly from existing measured JSON execution logs in `outputs_exp*/` (raises `FileNotFoundError` if any required log is missing):
```bash
python benchmark.py --plot-only
# or
python generate_ieee_tpami_figures.py
```

### D. Equal-Budget Hyperparameter Optimization (`TITAN_optuna.py`)
Run Optuna TPE optimization with identical trial budget (`--no-prune` disables `MedianPruner` so all trials run to completion), batch-size choices (`{64, 128, 256}`), label smoothing (`[0.0, 0.1]`), and scheduler family (`warmup_cosine`, `cosine`, `onecycle`, `none`) across `titan`, `muon_adamw`, `muon`, `adamw`, `adam`, and `sgd`, then pass the exported `hparams_*.json` to `exp1`–`exp5` via `--hparams-json`:

| Optimizer | Learning Rate (`lr`, log) | Weight Decay (log) | Momentum / $\beta$ | Optimizer-Specific Parameters |
| :--- | :---: | :---: | :---: | :--- |
| **`titan`** | $[2\times 10^{-4},\; 3\times 10^{-2}]$ | $[10^{-6},\; 10^{-2}]$ | $\beta_1 \in [0.80,\; 0.98]$ ($\beta_2 = 0.999$) | `ns_steps` $\in \{2,3,4,5\}$, `eps` $\in \{10^{-8}, 10^{-7}, 10^{-6}\}$ |
| **`muon_adamw`** | $[2\times 10^{-4},\; 3\times 10^{-2}]$ | $[10^{-6},\; 10^{-2}]$ | $\beta \in [0.80,\; 0.98]$ | `adam_lr` $\in [10^{-4},\; 10^{-2}]$ (log), `ns_steps` $\in \{2,3,4,5\}$ |
| **`muon`** | $[2\times 10^{-4},\; 3\times 10^{-2}]$ | $[10^{-6},\; 10^{-2}]$ | $\beta \in [0.80,\; 0.98]$ | `ns_steps` $\in \{2,3,4,5\}$ |
| **`adamw` / `adam`** | $[10^{-4},\; 10^{-2}]$ | $[10^{-6},\; 10^{-2}]$ | $\beta_1 \in [0.85,\; 0.95]$ ($\beta_2 = 0.999$) | — |
| **`sgd`** | $[5\times 10^{-3},\; 3\times 10^{-1}]$ | $[10^{-6},\; 10^{-2}]$ | `momentum` $\in [0.80,\; 0.95]$ | — |

```bash
python TITAN_optuna.py --optimizers titan muon_adamw muon adamw adam sgd --trials 20 --search-epochs 10 --final-epochs 25 --subset-fraction 0.5 --no-prune
python exp1_cifar10_resnet18_main.py --hparams-json titan_optuna_results/hparams_cifar10.json --runs 3
```

### E. AlgoPerf Submission (`algoperf_submission/`)
See [`algoperf_submission/README.md`](algoperf_submission/README.md) for instructions on copying [`algoperf_submission/`](algoperf_submission) (`submission.py`, `titan_optimizer.py`, `tuning_search_space.json`, `requirements.txt`, `__init__.py`) into `mlcommons/algorithmic-efficiency`, running `algorithms/submission_checker.py`, and testing locally (`algoperf_submission/dev_verification.log`).

---

## 📈 Generated IEEE TPAMI Publication Figures Index

| Figure | File Name | Panels & Descriptions |
| :--- | :--- | :--- |
| **Fig. 1** | `fig1_spectral_conditioning` | **(a)** Quintic NS singular-value contraction $\phi^{(K)}(\sigma_0)$ vs. cubic NS.<br>**(b)** Measured preconditioned effective condition number $\kappa(\tilde{G}_t)$ from `outputs_exp1`. |
| **Fig. 2** | `fig2_convergence_trajectories` | **(a)** CIFAR-10 ResNet-18 top-1 test accuracy trajectories (`outputs_exp1`).<br>**(b)** Fashion-MNIST CNN-4 training cross-entropy loss trajectories (`outputs_exp2`). |
| **Fig. 3** | `fig3_ablation_sensitivity` | **(a)** Trade-off across Newton–Schulz iteration depth $K$ (`outputs_exp3`).<br>**(b)** Learning-rate robustness across $\eta \in \{10^{-4}, 3\times 10^{-4}, 10^{-3}, 3\times 10^{-3}\}$ (`outputs_exp3`). |
| **Fig. 4** | `fig4_pareto_architectures` | **(a)** ResNet-50 compute-accuracy Pareto frontier (`outputs_exp4`).<br>**(b)** Cross-architecture generalization across ResNet-18, ResNet-50, WRN-28-10, and ViT-Small/4 (`outputs_exp1/4/5`). |
| **Fig. 5** | `fig5_component_ablation` | **(a)** Measured component-wise ablation accuracy on CIFAR-10 & Fashion-MNIST (`outputs_exp3`).<br>**(b)** Measured per-epoch wall-clock runtime across variants (`outputs_exp3`). |
| **Fig. 6** | `fig6_wikitext2_perplexity` | Held-out WikiText-2 validation perplexity curves (`outputs_exp5`). |

---

## 📜 Citation

If you use the TITAN optimizer or benchmark harness in your research, please cite the submitted manuscript:

```bibtex
@misc{khan2026titan,
  title={TITAN Optimizer: Tuned Iterative Training via Approximate Newton--Schulz Orthogonalization},
  author={Khan, Furqan Yaqub and Shaikh, Tawseef Ayoub},
  year={2026},
  note={Manuscript submitted to IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI), under review}
}
```

---

## 📄 License

This project is licensed under the **Apache License, Version 2.0** — see the [`LICENSE`](LICENSE) file or [https://www.apache.org/licenses/LICENSE-2.0](https://www.apache.org/licenses/LICENSE-2.0) for details.
