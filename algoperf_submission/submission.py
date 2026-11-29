# Copyright 2026 Furqan Yaqub Khan and Tawseef Ayoub Shaikh.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""AlgoPerf (MLCommons Algorithmic Efficiency) PyTorch submission for TITAN.

Follows `algorithms/template/submission.py` and the PyTorch external-tuning
baseline pattern (`pytorch_nadamw_full_budget.py`) in
`mlcommons/algorithmic-efficiency` under Apache License 2.0.
"""

from __future__ import annotations

import inspect
from pathlib import Path
import sys
from typing import Any, Dict, Iterator, List, Optional, Tuple

import torch
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

try:
    import torch.distributed.nn as dist_nn
except ImportError:
    dist_nn = None

try:
    from algoperf import spec
    from algoperf.pytorch_utils import pytorch_setup

    USE_PYTORCH_DDP = pytorch_setup()[0]
except ImportError:  # Allows standalone unit testing without algoperf installed.
    class _SpecFallback:
        Workload = Any
        ParameterContainer = Any
        ParameterTypeTree = Any
        ModelAuxiliaryState = Any
        Hyperparameters = Any
        LossType = Any
        OptimizerState = Dict[str, Any]
        RandomState = Any
        Tensor = torch.Tensor
        UpdateReturn = Tuple[Any, Any, Any]

        class ForwardPassMode:
            TRAIN = "train"
            EVAL = "eval"

    spec = _SpecFallback()
    USE_PYTORCH_DDP = False

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from titan_optimizer import TITAN  # noqa: E402


_BATCH_SIZES: Dict[str, int] = {
    "criteo1tb": 262_144,
    "fastmri": 32,
    "imagenet_resnet": 1024,
    "imagenet_resnet_silu": 512,
    "imagenet_resnet_gelu": 512,
    "imagenet_vit": 1024,
    "librispeech_conformer": 256,
    "librispeech_deepspeech": 256,
    "ogbg": 512,
    "wmt": 128,
    "finewebedu_lm": 64,
    "cifar": 128,
    "mnist": 16,
}


def get_batch_size(workload_name: str) -> int:
    """Return global training batch size for the given AlgoPerf workload."""
    if workload_name in _BATCH_SIZES:
        return _BATCH_SIZES[workload_name]
    for prefix, bsz in _BATCH_SIZES.items():
        if workload_name.startswith(prefix):
            return bsz
    raise ValueError(f"Unsupported workload name: {workload_name}.")


def _build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    step_hint: int,
    warmup_factor: float,
) -> torch.optim.lr_scheduler.LRScheduler:
    total_steps = max(1, int(step_hint))
    warmup_steps = min(total_steps - 1, max(0, int(warmup_factor * total_steps)))
    cosine_steps = max(1, total_steps - warmup_steps)
    cosine_decay = CosineAnnealingLR(optimizer, T_max=cosine_steps)
    if warmup_steps <= 0:
        return cosine_decay
    warmup = LinearLR(
        optimizer, start_factor=1e-10, end_factor=1.0, total_iters=warmup_steps
    )
    return SequentialLR(
        optimizer, schedulers=[warmup, cosine_decay], milestones=[warmup_steps]
    )


def init_optimizer_state(
    workload: spec.Workload,
    model_params: spec.ParameterContainer,
    model_state: spec.ModelAuxiliaryState,
    hyperparameters: spec.Hyperparameters,
    rng: spec.RandomState,
) -> spec.OptimizerState:
    """Initialize TITAN optimizer (with embedding/head exclusions) and warmup+cosine LR."""
    del model_state
    del rng

    lr = float(hyperparameters.learning_rate)
    weight_decay = float(getattr(hyperparameters, "weight_decay", 0.01))
    one_minus_beta1 = float(getattr(hyperparameters, "one_minus_beta1", 0.1))
    beta1 = max(0.0, min(0.9999, 1.0 - one_minus_beta1))
    beta2 = float(getattr(hyperparameters, "beta2", 0.999))
    eps = float(getattr(hyperparameters, "eps", 1e-8))
    ns_steps = int(getattr(hyperparameters, "ns_steps", 5))
    conv_mode = bool(getattr(hyperparameters, "conv_mode", False))
    warmup_factor = float(getattr(hyperparameters, "warmup_factor", 0.05))
    grad_clip = getattr(hyperparameters, "grad_clip", None)

    param_groups = TITAN.build_param_groups(
        model_params,
        weight_decay=weight_decay,
        conv_mode=conv_mode,
        exclude_embeddings=True,
        exclude_heads=True,
    )
    optimizer = TITAN(
        param_groups,
        lr=lr,
        weight_decay=weight_decay,
        betas=(beta1, beta2),
        eps=eps,
        ns_steps=ns_steps,
        matrix_mode=True,
        conv_mode=conv_mode,
        matrix_scale=True,
        max_grad_norm=grad_clip,
    )
    scheduler = _build_warmup_cosine_scheduler(
        optimizer,
        step_hint=getattr(workload, "step_hint", 1000),
        warmup_factor=warmup_factor,
    )
    return {"optimizer": optimizer, "scheduler": scheduler}


def update_params(
    workload: spec.Workload,
    current_param_container: spec.ParameterContainer,
    current_params_types: spec.ParameterTypeTree,
    model_state: spec.ModelAuxiliaryState,
    hyperparameters: spec.Hyperparameters,
    batch: Dict[str, spec.Tensor],
    loss_type: spec.LossType,
    optimizer_state: spec.OptimizerState,
    eval_results: List[Tuple[int, float]],
    global_step: int,
    rng: spec.RandomState,
    train_state: Optional[Dict[str, Any]] = None,
) -> spec.UpdateReturn:
    """Perform one forward/backward pass and TITAN + LR scheduler step."""
    del current_params_types
    del loss_type
    del eval_results
    del global_step
    del train_state

    current_model = current_param_container
    current_model.train()
    optimizer_state["optimizer"].zero_grad(set_to_none=True)

    model_fn_kwargs: Dict[str, Any] = {
        "params": current_model,
        "augmented_and_preprocessed_input_batch": batch,
        "model_state": model_state,
        "mode": spec.ForwardPassMode.TRAIN,
        "rng": rng,
        "update_batch_norm": True,
    }
    if hasattr(hyperparameters, "dropout_rate"):
        try:
            sig = inspect.signature(workload.model_fn)
            if "dropout_rate" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD
                for p in sig.parameters.values()
            ):
                model_fn_kwargs["dropout_rate"] = hyperparameters.dropout_rate
        except (TypeError, ValueError):
            model_fn_kwargs["dropout_rate"] = hyperparameters.dropout_rate

    logits_batch, new_model_state = workload.model_fn(**model_fn_kwargs)

    loss_kwargs: Dict[str, Any] = {
        "label_batch": batch["targets"],
        "logits_batch": logits_batch,
    }
    try:
        loss_sig = inspect.signature(workload.loss_fn)
        if "mask_batch" in loss_sig.parameters:
            loss_kwargs["mask_batch"] = batch.get("weights")
        if "label_smoothing" in loss_sig.parameters:
            loss_kwargs["label_smoothing"] = getattr(
                hyperparameters, "label_smoothing", 0.0
            )
    except (TypeError, ValueError):
        loss_kwargs["mask_batch"] = batch.get("weights")
        loss_kwargs["label_smoothing"] = getattr(hyperparameters, "label_smoothing", 0.0)

    loss_dict = workload.loss_fn(**loss_kwargs)
    summed_loss = loss_dict["summed"]
    n_valid_examples = loss_dict["n_valid_examples"]
    if USE_PYTORCH_DDP and dist_nn is not None:
        summed_loss = dist_nn.all_reduce(summed_loss)
        n_valid_examples = dist_nn.all_reduce(n_valid_examples)
    loss = summed_loss / n_valid_examples

    loss.backward()

    optimizer_state["optimizer"].step()
    optimizer_state["scheduler"].step()

    return (optimizer_state, current_param_container, new_model_state)


def prepare_for_eval(
    workload: spec.Workload,
    current_param_container: spec.ParameterContainer,
    current_params_types: spec.ParameterTypeTree,
    model_state: spec.ModelAuxiliaryState,
    hyperparameters: spec.Hyperparameters,
    loss_type: spec.LossType,
    optimizer_state: spec.OptimizerState,
    eval_results: List[Tuple[int, float]],
    global_step: int,
    rng: spec.RandomState,
) -> spec.UpdateReturn:
    """Return parameters and state unchanged for evaluation."""
    del workload
    del current_params_types
    del hyperparameters
    del loss_type
    del eval_results
    del global_step
    del rng
    return (optimizer_state, current_param_container, model_state)


def data_selection(
    workload: spec.Workload,
    input_queue: Iterator[Dict[str, spec.Tensor]],
    optimizer_state: spec.OptimizerState,
    current_param_container: spec.ParameterContainer,
    model_state: spec.ModelAuxiliaryState,
    hyperparameters: spec.Hyperparameters,
    global_step: int,
    rng: spec.RandomState,
) -> Dict[str, spec.Tensor]:
    """Select the next pre-shuffled training batch from the input queue."""
    del workload
    del optimizer_state
    del current_param_container
    del model_state
    del hyperparameters
    del global_step
    del rng
    return next(input_queue)
