# HiSE-GLSN

This repository provides the experimental code and a small reproducibility dataset for HiGE on global liner shipping networks (GLSN). It covers two tasks: predicting unobserved links between ports, and predicting the next port and subsequent stops from a vessel's port-call history.

HiSN is a directed, weighted state graph that captures how a vessel's next port depends on its arrival history. DiSE is the graph encoder. HiGE combines the two. The experiments also include eight baseline encoders on a first-order network (FON).

## Data and Repository Structure

The reproducibility dataset contains a fixed subset of the original port-call sequences are stored in `data/trajectories.csv`. Each task uses its own fixed data splits, training graphs, and evaluation samples so that all methods are compared under the same conditions.

| Path | Purpose |
| --- | --- |
| `run_link_prediction.py` | Entry point for link prediction |
| `run_next_port_prediction.py` | Entry point for next-port and multistep forecasting |
| `run_random_walk.py` | Entry point for the parameter-free random walk baselines for both tasks |
| `hige/link/` | Link prediction training and evaluation |
| `hige/next_port/` | Forecasting model training, multistep scoring, and ensembling |
| `hige/models/` | DiSE and the eight FON baseline encoders |
| `hige/shared/` | Graph loading, state sampling, and random walks |
| `data/link_prediction/` | Fixed splits, training graphs, and candidate port pairs for link prediction |
| `data/next_port/` | Fixed vessel-level splits, training graphs, and evaluation queries for forecasting |
| `reference_predictions/` | Archived prediction scores and evaluation checks, organized under `link/` and `next_port/` |
| `versions.txt` | Training environment and dependency versions |


Run these commands from the repository root. The `recorded` mode recomputes metrics from archived prediction scores without retraining the models or using a GPU.

```bash
python run_link_prediction.py recorded
python run_next_port_prediction.py recorded
```

The results are written to `results/recorded/`:

| File | Contents |
| --- | --- |
| `link.csv` | AP, ROC-AUC, MRR, Hits@1, Hits@5, and Hits@10 |
| `next_port.csv` | Arrival probabilities at steps 1–3 (A1, A2, A3), their mean (Mean), full three-step path probability (FP3), and next-port Top-1 accuracy |
| `next_port_seeds.csv` | Results for the three HiGE ensemble seeds and the sample standard deviation across them |
| `next_port_paired.csv` | Intervals for paired differences, estimated by resampling vessels while keeping predictions fixed |

A1, A2, and A3 measure the average probability assigned to the observed arrival port at each forecast step. Next-port Top-1 accuracy measures how often the highest-scoring port matches the observed next port.

## Retrain Models and Run Baselines

Neural model training uses Linux, Python 3.10, and CUDA. See `versions.txt` for dependency versions. Training uses the fixed graphs and samples included in the repository. It does not rebuild the graphs from the original trajectory CSV.

```bash
python run_link_prediction.py train --gpu 0
python run_next_port_prediction.py train --gpu 0
```

Training results are written to `results/train/`, and logs and checkpoints are stored in `work/`. The following command evaluates the first-order random walk on FON and the state-conditioned random walk on HiSN using the same data. Results are written to `results/walk/`.

```bash
python run_random_walk.py
```

