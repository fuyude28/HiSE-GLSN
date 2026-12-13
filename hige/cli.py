"""Reproduce the two HiGE tasks on the fixed 120-vessel subset."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "GCN": "GCN", "GCNII": "GCNII", "GAT": "GAT", "GATv2": "GATv2",
    "GraphSAGE": "w-GraphSAGE", "GIN": "w-GIN",
    "GraphSAINT": "GraphSAINT-RW", "PathGCN": "w-PathGCN",
}
METRICS = ("AP", "ROC-AUC", "MRR", "Hits@1", "Hits@5", "Hits@10")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def train(gpu, members, task):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, CUBLAS_WORKSPACE_CONFIG=":4096:8")

    def run(*args):
        subprocess.run([sys.executable, "-u", "-m", "hige.runner", *args], cwd=ROOT, env=env, check=True)

    run("init")
    if task in ("both", "next"):
        for seed in (42000, 43000, 44000):
            run("next", str(seed), gpu)
        run("baselines", gpu, *MODELS)
    if task == "next":
        return
    manifest = read(ROOT / "work/link/protocol.json")
    assert manifest["hige"]["batch"] == 64 and manifest["hige"]["draws"] == 5
    assert manifest["settings"]["batch"] == 4096
    assert manifest["hige"]["epochs"] == manifest["settings"]["epochs"] == 15
    for member in range(members):
        run("worker", "link", "DiSE", str(member))
    for model in MODELS:
        run("worker", "link", model, "0")


def score(scores, n):
    assert scores.shape == (2 * n + 50 * n,) and np.isfinite(scores).all()
    pos = scores[:n]
    neg = np.sort(scores[n:2 * n])
    sorted_pos = np.sort(pos)
    tp = n - np.searchsorted(sorted_pos, pos)
    fp = n - np.searchsorted(neg, pos)
    auc = (np.searchsorted(neg, pos, "left") + np.searchsorted(neg, pos, "right")) / (2 * n)
    alternatives = scores[2 * n:].reshape(n, 50)
    ranks = 1 + (alternatives > pos[:, None]).sum(1) + 0.5 * (alternatives == pos[:, None]).sum(1)
    return np.array([(tp / (tp + fp)).mean(), auc.mean(), (1 / ranks).mean(),
                     *((ranks <= k).mean() for k in (1, 5, 10))])


def main(task):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("recorded", "train"))
    parser.set_defaults(task=task)
    parser.add_argument("--gpu", default="0", help="CUDA device for train mode")
    if task != "next":
        parser.add_argument("--repeat", action="store_true", help="train four separate HiGE link fits")
    else:
        parser.set_defaults(repeat=False)
    args = parser.parse_args()
    members = 4 if args.mode == "recorded" or args.repeat else 1
    archived = args.mode == "recorded"
    if not archived:
        train(args.gpu, members, args.task)
    if args.task in ("both", "next"):
        subprocess.run([sys.executable, "-m", "hige.next_port.archived_scores", args.mode], cwd=ROOT, check=True)
    if args.task == "next":
        return

    root = ROOT / ("reference_predictions/link" if archived else "work/link/runs")
    source = root / ("HiGE" if archived else "HiSN/DiSE")
    candidate = ROOT / "data/link_prediction/candidates.npz"
    graph = ROOT / "data/link_prediction/graphs/HiSN_smooth/graph.npz"
    candidate_hash = sha(candidate)
    with np.load(candidate) as data:
        n = len(data["test_pos"])
        n_train = len(data["train_y"])
        np.testing.assert_array_equal(data["test_y"], np.repeat([1, 0], n))
        np.testing.assert_array_equal(data["test_pairs"][:n], data["test_pos"])
        assert n_train == 2614 and n == 100 and len(data["ranking"]) == 50 * n

    rows, predictions = [], []
    updates = 15 * ((n_train + 63) // 64)
    for i in range(members):
        pred = source / f"learner_{i}.npy"
        info = read(source / f"learner_{i}_complete.json")
        history = read(source / f"learner_{i}_history.json")
        assert [h["epoch"] for h in history] == list(range(1, 16))
        assert sha(pred) == info["prediction_sha256"] and sha(graph) == info["graph_sha256"]
        scores = np.load(pred)
        predictions.append(scores)
        rows.append((f"HiGE learner {i}", "state and neighbor sampling", 64, updates, *score(scores, n)))
    if members > 1:
        metrics = np.array([score(p, n) for p in predictions])
        ensemble = np.mean(predictions, axis=0)
        if archived:
            info = read(source / "metrics.json")
            assert info["candidate_sha256"] == candidate_hash
            assert hashlib.sha256(ensemble.astype("<f8", copy=False).tobytes()).hexdigest() == info["ensemble_scores_sha256"]
        rows.extend([
            ("HiGE single mean", "four independent scores", 64, updates, *metrics.mean(0)),
            ("HiGE single sample SD", "four independent scores", 64, updates, *metrics.std(0, ddof=1)),
            ("HiGE ensemble", "four-model average", 64, updates, *score(ensemble, n)),
        ])
    for model, label in MODELS.items():
        folder = root / "FON" / model
        info = read(folder / "metrics.json")
        assert info["candidate_sha256"] == candidate_hash
        assert info["epochs"] == 15 and info["runs"] == 1 and info["n_train"] == n_train
        with np.load(folder / "predictions.npz") as z:
            metrics = score(np.r_[z["test_scores"], z["ranking_scores"]], n)
        keys = ("ap", "roc_auc", "mrr", "hits_at_1", "hits_at_5", "hits_at_10")
        np.testing.assert_allclose(metrics, [info[k] for k in keys], atol=1e-10, rtol=0)
        graph_mode = "GraphSAINT sampled subgraph (train)" if model == "GraphSAINT" else "full graph"
        rows.append((f"FON+{label}", graph_mode, 4096, 15, *metrics))
    output = ROOT / "results" / args.mode / "link.csv"
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("method", "graph_mode", "edge_batch", "updates_per_learner", *METRICS))
        writer.writerows(rows)
    print(output)

