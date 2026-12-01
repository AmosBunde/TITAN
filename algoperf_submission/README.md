# TITAN AlgoPerf Submission (External Tuning Ruleset)

This self-contained folder implements the MLCommons Algorithmic Efficiency (**AlgoPerf**) PyTorch submission interface (`algorithms/template/submission.py`) for the **TITAN** optimizer under **Apache License 2.0**.

## Contents
- `__init__.py`: Package marker required by `submission_runner.py`.
- `titan_optimizer.py`: Self-contained copy of the canonical `TITAN` optimizer so the submission directory can be copied directly into `mlcommons/submissions_algorithms/external_tuning/titan/` without external path dependencies.
- `submission.py`: Defines `get_batch_size`, `init_optimizer_state`, `update_params`, `prepare_for_eval`, and `data_selection` using single-phase `TITAN` plus a warning-free `LambdaLR` linear warmup + cosine decay schedule.
- `tuning_search_space.json`: Workload-agnostic external tuning search space applied identically across all AlgoPerf workloads.
- `requirements.txt`: Dependency declaration for AlgoPerf submission packaging.
- `dev_verification.log`: Measured output from running `algorithms/submission_checker.py`, 3 external-tuning trials of `submission_runner.py` on the `mnist` development workload (`--torch_compile=False`), and a Criteo1TB `embedding_chunk_{i}` / output-head parameter-routing verification test. *(Note: running `--workload=cifar` on upstream `mlcommons/algorithmic-efficiency` HEAD currently hits an upstream `AttributeError: module 'algoperf.data_utils' has no attribute 'dataloader_iterator_wrapper'` in `algoperf/workloads/cifar/cifar_pytorch/workload.py`.)*

## Design Choices Addressed from Review
1. **Criteo & Raw-Parameter Embeddings:** Beyond `nn.Embedding` modules and `workload.is_output_params`, `init_optimizer_state` passes `exclude_names=("embedding", "embed_tokens", "token_emb", "pos_emb", "cls_token", "class_token", "wte", "wpe")` and checks `workload.model_params_types == ParameterType.EMBEDDING` so raw parameter chunks (such as `embedding_chunk_{i}` in `criteo1tb_pytorch/models.py`) and token/class embeddings stay on the adaptive AdamW branch instead of Newton–Schulz orthogonalization.
2. **External Tuning of `conv_mode`:** `"conv_mode": {"feasible_points": [false, true]}` is included in `tuning_search_space.json` so external tuning evaluates both strict-2D Newton–Schulz (`false`) and flattened 4D+ convolution orthogonalization (`true`) without workload-specific overrides.
3. **Single-Phase Schedule (No SGD Phase):** Any two-phase TITAN→SGD transition discussed on the MLCommons mailing list has been intentionally dropped; `submission.py` runs single-phase `TITAN` with linear warmup + cosine LR decay throughout training.
4. **Standalone Packaging:** `titan_optimizer.py` is bundled inside `algoperf_submission/` alongside `submission.py`, `__init__.py`, `tuning_search_space.json`, and `requirements.txt`.

## Local Development Workload Verification
To test locally inside [`mlcommons/algorithmic-efficiency`](https://github.com/mlcommons/algorithmic-efficiency) on `mnist` and `cifar`:
1. Copy the contents of `algoperf_submission/` (`__init__.py`, `titan_optimizer.py`, `submission.py`, `tuning_search_space.json`, `requirements.txt`) into `external_tuning/titan/` (or `submissions/titan/` inside `algorithmic-efficiency`).
2. Run the AlgoPerf submission structure checker and runner on the `mnist` and `cifar` development workloads:
   ```bash
   python3 algorithms/submission_checker.py path/to/submission_root
   python3 submission_runner.py \
     --framework=pytorch \
     --workload=mnist \
     --tuning_ruleset=external \
     --experiment_dir=/tmp/titan_algoperf_dev \
     --experiment_name=titan_mnist_dev \
     --submission_path=submissions/titan/submission.py \
     --tuning_search_space=submissions/titan/tuning_search_space.json \
     --num_tuning_trials=1
   python3 submission_runner.py \
     --framework=pytorch \
     --workload=cifar \
     --tuning_ruleset=external \
     --experiment_dir=/tmp/titan_algoperf_dev \
     --experiment_name=titan_cifar_dev \
     --submission_path=submissions/titan/submission.py \
     --tuning_search_space=submissions/titan/tuning_search_space.json \
     --num_tuning_trials=1
   ```
   *(On Windows hosts without Triton support for `torch.compile`, pass `--torch_compile=False`.)*
