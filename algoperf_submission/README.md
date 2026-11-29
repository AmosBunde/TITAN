# TITAN AlgoPerf Submission (External Tuning Ruleset)

This folder implements the MLCommons Algorithmic Efficiency (**AlgoPerf**) PyTorch submission interface (`algorithms/template/submission.py`) for the **TITAN** optimizer (`titan_optimizer.py`) under **Apache License 2.0**.

## Contents
- `submission.py`: Defines `get_batch_size`, `init_optimizer_state`, `update_params`, `prepare_for_eval`, and `data_selection` using `TITAN` (`TITAN.build_param_groups` to exclude embeddings and output heads from Newton–Schulz) plus a `LinearLR` warmup + `CosineAnnealingLR` schedule.
- `tuning_search_space.json`: Workload-agnostic external tuning search space applied identically across all AlgoPerf workloads.

## Local Development Workload Verification
To test locally inside a clone of [`mlcommons/algorithmic-efficiency`](https://github.com/mlcommons/algorithmic-efficiency) on `cifar` or `mnist`:
1. Copy `titan_optimizer.py`, `algoperf_submission/submission.py`, and `algoperf_submission/tuning_search_space.json` into a new submission folder inside `algorithmic-efficiency` (or `submissions_algorithms`).
2. Run the AlgoPerf submission runner on the `cifar` / `mnist` development workloads:
   ```bash
   python3 submission_runner.py \
     --framework=pytorch \
     --workload=cifar \
     --experiment_dir=/tmp/titan_algoperf_dev \
     --experiment_name=titan_dev \
     --submission_path=submissions/titan/submission.py \
     --tuning_search_space=submissions/titan/tuning_search_space.json \
     --num_tuning_trials=1
   ```
