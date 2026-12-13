"""Recompute next-port metrics and paired intervals from per-vessel predictions."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
MODELS = ("GCN", "GCNII", "GAT", "GATv2", "GraphSAGE", "GIN", "GraphSAINT", "PathGCN")
SEEDS = (42000, 43000, 44000)
METRICS = ("A1", "A2", "A3", "Mean", "FP3", "Top1")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def score(folder, queries):
    with np.load(folder / "per_vessel.npz") as z:
        assert z["mmsi"].tolist() == queries["mmsi"]
        assert z["targets"].tolist() == queries["targets"]
        columns = dict(zip(z["columns"], z["values"].T))
    arrival = [columns[f"arrival{k}"] for k in (1, 2, 3)]
    values = np.column_stack([*arrival, sum(arrival) / 3, columns["path3"], columns["top1"]])
    expected = read(folder / "metrics.json")["all"]
    keys = ("arrival1", "arrival2", "arrival3", "arrival_mean", "path3", "top1")
    np.testing.assert_allclose(values.mean(axis=0), [expected[k] for k in keys], atol=1e-10, rtol=0)
    return values


def evaluate(mode):
    for path, digest in read(ROOT / "files.json").items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest, path
    archived = mode == "recorded"
    source = ROOT / ("reference_predictions/next_port" if archived else "work")
    data = ROOT / "data/next_port"
    queries = read(data / "test_queries.json")
    assert queries["mmsi"] == read(data / "membership.json")["test"]
    n = len(queries["mmsi"])
    assert n == 20
    by_seed = np.array([score(source / (f"HiGE/seed_{seed}" if archived else
                                      f"hige/seed_{seed}/outer/HiSN_smooth/evaluation/test"), queries)
                        for seed in SEEDS])
    reference = by_seed.mean(axis=0)
    rows = [["HiGE", len(SEEDS), *reference.mean(axis=0)]]
    seed_means = by_seed.mean(axis=1)
    paired = []
    rng = np.random.default_rng(20261213)
    # Preserve the paper scorer's RNG position after its three link bootstrap draws.
    for _ in range(3):
        rng.multinomial(100, np.full(100, 0.01), 5000)
    weights = rng.multinomial(n, np.full(n, 1 / n), 5000).astype(float)
    for model in MODELS:
        folder = f"FON/{model}" if archived else f"next/runs/FON_raw/{model}/evaluation/test"
        data = score(source / folder, queries)
        label = "FON+" + ("GraphSAINT-RW" if model == "GraphSAINT" else model)
        rows.append([label, 1, *data.mean(axis=0)])
        for col in (0, 3, 5):
            diff = reference[:, col] - data[:, col]
            paired.append(["next", METRICS[col], label, diff.mean(),
                           *np.quantile(weights @ diff / n, [0.025, 0.975])])

    output = ROOT / "results" / mode
    output.mkdir(parents=True, exist_ok=True)

    def write(name, header, records):
        path = output / f"{name}.csv"
        with path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            writer.writerows(records)
        print(path)

    write("next_port", ("model", "seeds", *METRICS), rows)
    write("next_port_seeds", ("seed", *METRICS),
          [[seed, *row] for seed, row in zip(SEEDS, seed_means)]
          + [["SD", *seed_means.std(axis=0, ddof=1)]])
    write("next_port_paired", ("setting", "metric", "baseline", "HiGEMinusBaseline", "low", "high"), paired)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("recorded", "train"))
    evaluate(parser.parse_args().mode)
