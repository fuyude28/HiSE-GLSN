"""Training-only conditional support for a fixed evaluation query history."""

from collections import Counter

import numpy as np

GROUPS = ('0', '1-5', '6-20', '>20')

def support_groups(paths, histories):
    counts = Counter()
    for path in paths:
        # Terminal pairs without an observed successor provide no observation
        # of P(next | previous,current). Never bridge independently stored rows.
        for i in range(len(path) - 2):
            counts[tuple(path[i:i+2])] += 1
    short = np.array([len(h) < 2 for h in histories], dtype=bool)
    support = np.array([counts.get(tuple(h[-2:]), 0) if len(h) >= 2 else 0 for h in histories], dtype=np.int64)
    labels = np.select([support == 0, support <= 5, support <= 20], [0, 1, 2], default=3).astype(np.int8)
    return support, labels, short

def paired_bootstrap(values, seed=20261125, repetitions=2000):
    if len(values) == 0:
        return dict(mean=None, ci95=None, n=0)
    rng = np.random.default_rng(seed)
    out = np.empty((repetitions, values.shape[1]))
    for start in range(0, repetitions, 40):
        indices = rng.integers(len(values), size=(min(40, repetitions-start), len(values)))
        out[start:start+len(indices)] = values[indices].mean(axis=1)
    return dict(mean=values.mean(axis=0).tolist(), ci95=np.quantile(out, [.025, .975], axis=0).T.tolist(),
                n=len(values), repetitions=repetitions)
