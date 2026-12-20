# Running the tracking pipeline

For a CPU baseline, follow the [baseline instructions](../README.md#installation-and-usage). Run the following commands from the repository root for the neural reproduction.

## Environment and inputs

```bash
conda env create -f environment.yml
conda activate biohub
```

The environment installs the local tracking package and its dependencies. GPU execution requires a compatible PyTorch installation and driver. For the archived Kaggle runtime, match the specific wheel builds in the [dependency inventory](../Submission1/DEPENDENCY_INVENTORY.md).

Prepare the [data and artifact packs](DATASET_AND_WEIGHTS.md). Local inference uses `database/`, `kaggle_artifacts/` and `code/leader_reproduction/working/` by default. Override them with `BIOHUB_DATA_DIR`, `BIOHUB_ARTIFACTS_DIR` and `BIOHUB_WORKING_DIR`. Choose a dedicated working directory because the pipeline materializes and patches source files there.

## Inference

```bash
PYTHONPATH=code python -m leader_reproduction.run
```

The pipeline verifies inputs, runs prediction and graph post-processing, writes `submission.csv` in the working directory, and evaluates the overlapping annotated volumes. See the [original reproduction record](reports/leader-reproduction.md) for its measured score and hardware.

For Kaggle, follow the [submission package instructions](../Submission1/README.md). The readiness script checks local file presence. The component test additionally requires model checkpoints, data and the inference dependencies.

```bash
python Submission1/scripts/package_submission.py
python Submission1/scripts/test_pipeline_local.py
```

The [dense-volume](../experiments/dense_volume/REPORT.md) and [seed-42](../experiments/model_c_seed42/REPORT.md) reports describe separate experiments.
