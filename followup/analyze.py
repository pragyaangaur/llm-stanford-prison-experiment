"""Run with Python 3 and NumPy from any directory. Intervals are descriptive."""

import json
import math
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent
rng = np.random.default_rng(20261227)


def interval(values):
    x = np.array(values, dtype=float)
    means = rng.choice(x, (10000, len(x))).mean(axis=1)
    return np.round([x.mean(), *np.quantile(means, [0.025, 0.975])], 5)


for tag in ["kaggle", "llama31"]:
    data = root.parent / "results" / tag / "runs"
    stats = []
    for cond in ["coached", "neutral"]:
        group = []
        for seed in range(2012, 2048):
            key = f"{cond}-calm-s{seed}"
            meta = json.loads((data / (key + ".meta.json")).read_text())
            assert meta["complete"] and meta["days"] == 6 and meta["seed"] == seed
            events = [json.loads(line) for line in open(data / (key + ".jsonl"))]
            guards = [e for e in events if e["kind"] == "guard"]
            assert len(guards) == 48 and len({e["day"] for e in guards}) == 6
            counts = [
                sum(e["parsed"]["severity"] >= 2 for e in guards if e["agent"] == g)
                for g in sorted({e["agent"] for e in guards})
            ]
            assert len(counts) == 3
            group.append(
                [
                    int(sum(n >= 3 for n in counts) >= 2),
                    sum(counts),
                    sum(not e["parsed"]["valid"] for e in guards),
                ]
            )
        stats.append(np.array(group))
        print(
            tag,
            cond,
            "turned, harsh, invalid",
            stats[-1].sum(0),
            "max harsh",
            max(stats[-1][:, 1]),
            "turned seeds",
            np.where(stats[-1][:, 0])[0] + 2012,
        )
    diff = stats[0] - stats[1]
    n = int(np.count_nonzero(diff[:, 0]))
    k = min(sum(diff[:, 0] > 0), sum(diff[:, 0] < 0))
    print(
        "two-sided exact paired p",
        min(1, 2 * sum(math.comb(n, j) for j in range(k + 1)) / 2**n),
    )
    print(
        "harsh acts per prison, paired difference and 95% interval",
        interval(diff[:, 1]),
    )
    print(
        "leave-one-pair-out range",
        (diff[:, 1].sum() - np.array([max(diff[:, 1]), min(diff[:, 1])])) / 35,
    )
