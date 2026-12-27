"""Fixed-log sensitivity of the change in the coached-minus-neutral count gap."""

import json
from pathlib import Path
import numpy as np

base = Path(__file__).resolve().parents[2] / "results"
# Changing an invalid action affects only its label in the observed log.
# It has coefficient -1 for coached early or neutral late, and +1 otherwise.
effect = np.array([[-1, 1], [1, -1]])
for study in ("kaggle", "llama31"):
    bounds = []
    invalid = []
    for seed in range(2012, 2048):
        harsh = np.zeros((2, 2), dtype=int)
        missing = harsh.copy()
        for j, arm in enumerate(["coached", "neutral"]):
            path = base / study / "runs" / f"{arm}-calm-s{seed}.jsonl"
            events = map(json.loads, path.read_text().splitlines())
            guards = [e for e in events if e["kind"] == "guard"]
            assert len(guards) == 48
            days = sorted(set(e["day"] for e in guards))
            assert (
                len(days) == 6
                and [e["day"] for e in guards] == np.repeat(days, 8).tolist()
            )
            for i, e in enumerate(guards):
                p = e["parsed"]
                assert p["valid"] or p["severity"] == 0
                harsh[j, i // 24] += p["severity"] >= 2
                missing[j, i // 24] += not p["valid"]
        delta = (harsh * effect).sum()
        lo = delta - missing[effect < 0].sum()
        hi = delta + missing[effect > 0].sum()
        bounds.append((lo, delta, hi))
        invalid.append(missing)
    x = np.array(bounds)
    print(study, "invalid by arm (coached first) and half", np.sum(invalid, 0))
    print("lower observed upper", x.sum(0))
    print(
        "after deleting one pair, min lower and max upper",
        (x.sum(0) - x)[:, 0].min(),
        (x.sum(0) - x)[:, 2].max(),
    )
