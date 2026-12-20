# Biohub 3D cell tracking

This repository studies how to recover cell lineages from time series of 3D embryo microscopy. Each prediction is a directed graph. Nodes locate cell centers in space and time, and edges connect cells to their successors or daughters.

## Architecture and methodology

The starter baseline detects bright connected components and links them across frames by distance. The neural pipeline detects centers with a temporal 3D U-Net, scores candidate associations with a node transformer, and selects links by integer linear programming. The reference inference notebook combines two pretrained seeds and forward/backward association probabilities. Subsequent graph processing repairs gaps and divisions, using a separate DeepCenter model to check candidate repairs. [Model details](docs/MODEL_ARCHITECTURES.md)

**Reproduced work.** The nearest-neighbor starter, geometric-fusion notebook, tracking models and pretrained checkpoints are upstream work. The repository credits Pilkwang Kim for the tracking support packs, Yusuke Togashi for harmonic fusion, and Rayk Kretzschmar for the validator sweep approach. [Reference notebooks](notebooks/reference/) · [Notebook analysis](docs/reports/reference-notebook-analysis.md)

**Work documented here.** The repository contains a local reproduction of the reference pipeline, classical detector and centroid-refinement comparisons, dense-volume error analysis and post-processing ablations, a seed-42 training and diversity study, and an offline Kaggle port. [Dataset analysis](docs/reports/dataset-analysis.md) · [Experiments](experiments/) · [Submission notebook](Submission1/notebook/submission1.ipynb)

## Recorded results

The records below use four locally annotated volumes. The metric column follows each source. The post-processing sweep selected its configuration on these volumes, so its score includes model selection.

| Run | Recorded metric | Value | Evidence |
| --- | --- | ---: | --- |
| Starter baseline reproduction | Combined score | 0.04462 | [Baseline report](code/baseline/BASELINE_RESULTS.md) |
| Classical detector, quadratic centroid refinement | Combined score | 0.50916 | [Refinement CSV](code/detectors/classical_v2/refinement_results.csv) |
| Geometric-fusion reproduction | Local proxy | 0.89448 | [Reproduction report](docs/reports/leader-reproduction.md) |
| Selected post-processing combination | Local proxy | 0.89759 | [Selection record](experiments/baseline_combo/ppsweep_selected.json) |
| Dense-volume variant with motion gate | Overall local score | 0.90017 | [Ablation CSV](experiments/dense_volume/RESULTS.csv) |

The seed-42 study separately reports **0.94725** on eight held-out volumes using accuracy × recall. The repository provides no independent leaderboard receipt for the upstream public score. [Seed-42 evaluation](experiments/model_c_seed42/REPORT.md)

## Installation and usage

From a checkout of this repository, create a Python environment. For the CPU starter baseline:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install numpy scipy pandas 'zarr>=3' pyyaml
python code/baseline/run_baseline.py --help
```

Place competition images under `database/test/` and matching GEFF annotations under `database/train/`. To run one volume, use the command below. The baseline writes its CSV and report to the locations in its YAML configuration. Use a copy with separate output paths to retain the archived report. [Baseline configuration](code/baseline/config.yaml)

```bash
python code/baseline/run_baseline.py --dataset 44b6_0113de3b
```

Neural inference additionally requires the tracking environment, pretrained artifact packs and suitable GPU resources. The offline notebook also requires a wheel bundle. [Setup and inference](docs/REPRODUCIBILITY_GUIDE.md) · [Dataset and weights](docs/DATASET_AND_WEIGHTS.md) · [Offline dependencies](Submission1/DEPENDENCY_INVENTORY.md)

## Repository guide

| Directory | Contents |
| --- | --- |
| [code](code/) | Baselines, evaluator, analysis scripts and reference pipeline port |
| [experiments](experiments/) | Sweep, dense-volume and seed-42 experiment records |
| [kaggle_source](kaggle_source/) | Tracking source used by the local package |
| [notebooks](notebooks/) | Harmonic-fusion notebook and reference notebooks |
| [Submission1](Submission1/) | Offline notebook, builder, support source and porting records |
| [docs](docs/) | Architecture, setup and technical reports |

See the [repository license](LICENSE). External data, notebooks and checkpoints retain their respective attribution and terms.
