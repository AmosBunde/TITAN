# TITAN AlgoPerf Submission (External Tuning Ruleset)

This folder implements the MLCommons Algorithmic Efficiency (**AlgoPerf**) PyTorch submission interface (`algorithms/template/submission.py`) for the **TITAN** optimizer (`titan_optimizer.py`) under **Apache License 2.0**.

## Contents
- `__init__.py`: Package marker required by `submission_runner.py`.
- `submission.py`: Defines `get_batch_size`, `init_optimizer_state`, `update_params`, `prepare_for_eval`, and `data_selection` using `TITAN` (`TITAN.build_param_groups` + `workload.is_output_params` to exclude embeddings and output heads from Newton–Schulz) plus a warning-free `LambdaLR` linear warmup + cosine decay schedule.
- `tuning_search_space.json`: Workload-agnostic external tuning search space applied identically across all AlgoPerf workloads.
- `requirements.txt`: Dependency declaration for AlgoPerf submission packaging.

## Local Development Workload Verification
To test locally inside a clone of [`mlcommons/algorithmic-efficiency`](https://github.com/mlcommons/algorithmic-efficiency) on `cifar` or `mnist`:
1. Copy `titan_optimizer.py` and the contents of `algoperf_submission/` (`__init__.py`, `submission.py`, `tuning_search_space.json`, `requirements.txt`) into a submission folder such as `external_tuning/titan/` (or `submissions/titan/` inside `algorithmic-efficiency`).
2. Run the AlgoPerf submission structure checker and runner on the `mnist` / `cifar` development workloads:
   ```bash
   python3 algorithms/submission_checker.py path/to/submission_root
   python3 submission_runner.py \
     --framework=pytorch \
     --workload=cifar \
     --tuning_ruleset=external \
     --experiment_dir=/tmp/titan_algoperf_dev \
     --experiment_name=titan_dev \
     --submission_path=submissions/titan/submission.py \
     --tuning_search_space=submissions/titan/tuning_search_space.json \
     --num_tuning_trials=1
   ```
