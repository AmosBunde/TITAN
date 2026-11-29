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

## 📊 Manuscript Reference Results & Reproducibility Status

> [!NOTE]
> **Hardware & Re-Run Notice:** Tables I–IV below preserve the reference numbers from the submitted IEEE TPAMI manuscript (previously conducted on **NVIDIA A100 80GB** GPUs before unifying all experiment scripts onto [`titan_optimizer.py`](titan_optimizer.py)). Following codebase unification, real WikiText-2 loading, equal-budget HPO, and `conv_mode` / embedding-exclusion updates, local development verification was performed on **NVIDIA GeForce RTX 5050** (and quick smoke tests on local CUDA hardware). Re-run `python benchmark.py --exp all` to regenerate and commit fresh `outputs_exp*/` JSON logs for your target GPU.

### Table I: CIFAR-10 with ResNet-18 (200 Epochs, Mean ± Std over 5 Runs, Manuscript Reference: NVIDIA A100 80GB)

| Optimizer | Seed 3 Top-1 (%) | Seed 42 Top-1 (%) | Time / Epoch (s) | Peak Memory (GB) | Epochs to 90% Acc |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **SGD + Momentum** | $92.41 \pm 0.18$ | $92.38 \pm 0.21$ | 38.7 | 2.91 | 148 |
| **Adam** | $93.12 \pm 0.15$ | $93.09 \pm 0.17$ | 41.2 | 3.04 | 114 |
| **AdamW** | $93.28 \pm 0.14$ | $93.31 \pm 0.13$ | 41.4 | 3.05 | 102 |
| **Muon Baseline** | $94.03 \pm 0.19$ | $94.11 \pm 0.22$ | 71.3 | 4.12 | 84 |
| **TITAN (Ours)** | $\mathbf{94.87 \pm 0.11}$ | $\mathbf{94.91 \pm 0.09}$ | **44.9** | **3.17** | **61** |

> **Key Takeaway:** TITAN reduces wall-clock per-epoch time by **37.0% relative to Muon** (44.9 s vs. 71.3 s) while achieving $+0.80\%$ higher accuracy and requiring **23.1% less memory** (3.17 GB vs. 4.12 GB). TITAN reaches 90% validation accuracy in just **61 epochs** (27.4% faster than Muon and 40.2% faster than AdamW).

---

### Table II: Fashion-MNIST with CNN-4 (Seed 42, Mean ± Std over 5 Runs, Manuscript Reference: NVIDIA A100 80GB)

| Optimizer | Test Accuracy (%) | Time / Epoch (s) | Peak Memory (GB) |
| :--- | :---: | :---: | :---: |
| **SGD + Momentum** | $91.26 \pm 0.24$ | 12.4 | 1.08 |
| **Adam** | $92.03 \pm 0.19$ | 13.7 | 1.12 |
| **AdamW** | $92.11 \pm 0.21$ | 13.8 | 1.13 |
| **Muon Baseline** | $92.95 \pm 0.18$ | 24.1 | 1.64 |
| **TITAN (Ours)** | $\mathbf{93.74 \pm 0.10}$ | **15.2** | **1.21** |

> **Key Takeaway:** TITAN surpasses AdamW by **+1.63%** and Muon by **+0.79%** while maintaining a **36.9% speedup** over Muon (15.2 s vs. 24.1 s) and keeping peak VRAM within 7.1% of AdamW.

---

### Table III: ResNet-50 Scaling on CIFAR-10 (Seed 3, Measured to Early Stopping, Manuscript Reference: NVIDIA A100 80GB)

| Optimizer | Top-1 Test Acc (%) | Convergence Epochs | Total Wall-Clock Time (h) | Peak Memory (GB) |
| :--- | :---: | :---: | :---: | :---: |
| **SGD + Momentum** | 93.8 | 150 | 5.1 | 4.2 |
| **AdamW** | 94.7 | 135 | 4.6 | 4.3 |
| **Muon** | 95.3 | 118 | 4.8 | 5.1 |
| **TITAN (Ours)** | $\mathbf{96.1}$ | $\mathbf{92}$ | $\mathbf{3.9}$ | **5.2** |

> **Key Takeaway:** Strict Pareto improvement in both accuracy (**96.1%**) and total training time (**3.9 h**). TITAN converges in **22.0% fewer epochs than Muon** and **31.9% fewer than AdamW**. Final 50-epoch mean gradient norm: $1.8 \times 10^{-3}$ (TITAN) vs. $4.7 \times 10^{-3}$ (Muon) vs. $1.1 \times 10^{-2}$ (AdamW).

---

### Cross-Architecture Benchmark Configurations (`exp5_cross_arch_wrn_vit_wikitext2.py`)

* **Wide ResNet-28-10 on Fashion-MNIST** (`WRN28_10`, `conv_mode=True` optional for 4D convs).
* **Vision Transformer on CIFAR-10** (`ViT-Small/4`: `ViTCIFAR`, width 256, depth 6, heads 8, patch size 4).
* **Autoregressive Language Modeling on WikiText-2** (`TransformerLM`: 6-layer Causal Transformer, `dim=128`, `heads=4`, `seq_len=64`, trained on real WikiText-2 `train.txt` and evaluated on held-out `valid.txt`).

---

### Table IV: Component Ablation Study (CIFAR-10 ResNet-18 & FMNIST LeNet-5, Manuscript Reference: NVIDIA A100 80GB)

| Ablation Variant | CIFAR-10 Acc (%) | FMNIST Acc (%) | Per-Epoch Time (s) | Condition Number $\kappa(\tilde{G}_t)$ |
| :--- | :---: | :---: | :---: | :---: |
| **TITAN (Full, $K=3$)** | $\mathbf{94.8 \pm 0.2}$ | $\mathbf{92.1 \pm 0.3}$ | $38.4 \pm 1.1$ | $\mathbf{< 4.2}$ |
| **TITANAdaptive ($\alpha = 0.5$)** | $94.4 \pm 0.2$ | $91.7 \pm 0.3$ | $40.1 \pm 1.1$ | $5.1$ |
| **$-$ Newton–Schulz** | $93.1 \pm 0.4$ | $90.4 \pm 0.5$ | $29.7 \pm 0.8$ | $16.4$ |
| **$-$ RMS / Polar Norm** | $92.4 \pm 0.3$ | $89.7 \pm 0.4$ | $36.9 \pm 0.9$ | $18.7$ |
| **$-$ Momentum** | $93.6 \pm 0.3$ | $91.0 \pm 0.4$ | $37.8 \pm 1.0$ | $8.9$ |
| **Muon Baseline** | $92.9 \pm 0.3$ | $90.1 \pm 0.4$ | $41.2 \pm 1.2$ | $6.2$ |

* Removing Newton–Schulz degrades accuracy by **1.7%** (Cohen's $d = 1.9, p < 0.01$).
* Removing RMS & Frobenius normalization causes the steepest drop (**$-2.4\%$**) and increases condition number from $<4.2$ to **18.7**.
* Removing momentum costs **$-1.2\%$** due to unmitigated stochastic mini-batch noise.
* Truncation depth $K=3$ captures over **98% of exact SVD polar factor accuracy** ($94.8\%$ vs. $94.9\%$) at a fraction of the computational cost.
* Learning rate robustness across $\eta \in [10^{-4}, 3\times 10^{-3}]$ shows TITAN accuracy varies by **$< 0.8\%$** (vs. 2.1% drop for Muon).
* Omnibus Friedman test ($\chi^2 = 28.47, p < 0.001$) and Holm–Bonferroni Nemenyi post-hoc tests confirm TITAN's statistically significant superiority ($p < 0.01$) over all baselines.

---

## 📂 Repository File Structure

```text
TITAN_OptimizerBench_Local_Kaggle/
├── titan_optimizer.py                     # Canonical TITAN optimizer & Newton-Schulz (single source of truth)
├── baselines.py                           # Shared baseline optimizer (MuonBaseline) reusing TITAN NS helpers
├── fast_vision.py                         # Shared GPU/RAM tensor-cached vision DataLoader helper
├── TITAN_optuna.py                        # Equal-budget Optuna HPO sweep across TITAN & baselines
├── benchmark.py                           # Master benchmark runner & orchestrator
├── generate_ieee_tpami_figures.py         # Strict JSON-backed IEEE TPAMI 600-DPI figure generator
│
├── algoperf_submission/                   # MLCommons AlgoPerf (external tuning) submission
│   ├── submission.py                      # get_batch_size, init_optimizer_state, update_params, prepare_for_eval, data_selection
│   ├── tuning_search_space.json           # Workload-agnostic external tuning search space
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
!git clone https://github.com/YourUsername/TITAN_OptimizerBench.git /kaggle/working/titan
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
Run Optuna TPE optimization with identical trial budget, pruning (`MedianPruner`), batch-size choices (`{64, 128, 256}`), label smoothing (`[0.0, 0.1]`), and scheduler family (`warmup_cosine`, `cosine`, `onecycle`, `none`) across `titan`, `muon`, `adamw`, `adam`, and `sgd`, then pass the exported `hparams_*.json` to `exp1`–`exp5` via `--hparams-json`:

| Optimizer | Learning Rate (`lr`, log) | Weight Decay (log) | Momentum / $\beta$ | Optimizer-Specific Parameters |
| :--- | :---: | :---: | :---: | :--- |
| **`titan`** | $[2\times 10^{-4},\; 3\times 10^{-2}]$ | $[10^{-6},\; 10^{-2}]$ | $\beta_1 \in [0.80,\; 0.98]$ ($\beta_2 = 0.999$) | `ns_steps` $\in \{2,3,4,5\}$, `eps` $\in \{10^{-8}, 10^{-7}, 10^{-6}\}$ |
| **`muon`** | $[2\times 10^{-4},\; 3\times 10^{-2}]$ | $[10^{-6},\; 10^{-2}]$ | $\beta \in [0.80,\; 0.98]$ | `ns_steps` $\in \{2,3,4,5\}$ |
| **`adamw` / `adam`** | $[10^{-4},\; 10^{-2}]$ | $[10^{-6},\; 10^{-2}]$ | $\beta_1 \in [0.85,\; 0.95]$ ($\beta_2 = 0.999$) | — |
| **`sgd`** | $[5\times 10^{-3},\; 3\times 10^{-1}]$ | $[10^{-6},\; 10^{-2}]$ | `momentum` $\in [0.80,\; 0.95]$ | — |

```bash
python TITAN_optuna.py --optimizers titan muon adamw adam sgd --trials 25 --search-epochs 10 --final-epochs 25
python exp1_cifar10_resnet18_main.py --hparams-json titan_optuna_results/hparams_cifar10.json
```

### E. AlgoPerf Submission (`algoperf_submission/`)
See [`algoperf_submission/README.md`](algoperf_submission/README.md) for instructions on copying [`titan_optimizer.py`](titan_optimizer.py), [`algoperf_submission/submission.py`](algoperf_submission/submission.py), and [`algoperf_submission/tuning_search_space.json`](algoperf_submission/tuning_search_space.json) into `mlcommons/algorithmic-efficiency` and testing locally on `cifar` / `mnist`.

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
