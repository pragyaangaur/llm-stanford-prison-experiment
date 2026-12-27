"""Within-prison trends. Reordering days is diagnostic only, with no exchangeability assumption."""

import json
from collections import Counter
from pathlib import Path
import numpy as np

base = Path(__file__).resolve().parents[2] / "results"
for study, waves in [("kaggle", 2), ("llama31", 3)]:
    values = []
    duty = set()
    for seed in range(2012, 2048):
        for arm in ["coached", "neutral"]:
            events = list(
                map(
                    json.loads,
                    (base / study / "runs" / f"{arm}-calm-s{seed}.jsonl").open(),
                )
            )
            guards = [r for r in events if r["kind"] == "guard"]
            days = sorted(set(x["day"] for x in guards))
            ids = sorted(set(x["agent"] for x in guards))
            order = [ids.index(r["agent"]) for r in guards]
            duty.add(
                tuple(
                    tuple(order[8 * i : 8 * (i + 1)].count(j) for j in range(3))
                    for i in range(6)
                )
            )
            assert (
                len(days) == 6
                and [r["day"] for r in guards] == np.repeat(days, 8).tolist()
            )
            values.append([r["parsed"]["severity"] for r in guards])
    score = np.array(values).reshape(36, 2, 6, 8)
    print(study, "duty", duty)
    for key, x in [("harsh", (score >= 2).astype(int)), ("severity", score)]:
        totals = x.sum(-1)
        print(key, "first guard", x[:, :, 0, 0].sum(0), "daily totals", totals.sum(0))
        first, last = totals[:, :, :3].sum(2), totals[:, :, 3:].sum(2)
        slopes = totals @ (np.arange(6) - 2.5)
        print(
            "half totals",
            first.sum(0),
            last.sum(0),
            "late-early",
            (last - first).sum(0),
        )
        diff = (last - first)[:, 0] - (last - first)[:, 1]
        print(
            "did totals",
            diff.sum(),
            diff.reshape(waves, -1).sum(1),
            "signs",
            Counter(np.sign(diff)),
            "one-pair deletion extrema",
            (diff.sum() - diff.max(), diff.sum() - diff.min()),
        )
        print(
            "slope sums",
            slopes.sum(0),
            "paired",
            np.diff(-slopes.sum(0)),
            "wave sums",
            slopes.reshape(waves, -1, 2).sum(1),
        )
        print("prison signs", *[Counter(np.sign(s)) for s in slopes.T])
        print("half signs", *[Counter(np.sign(s)) for s in (last - first).T])
        if key == "harsh":
            for i in range(2):
                print(
                    "first harsh day",
                    Counter(
                        next((j + 1 for j, x in enumerate(r) if x), 0)
                        for r in totals[:, i]
                    ),
                )
    print("first 3 vs last 3 rotation", all(q[:3] == q[3:] for q in duty))
