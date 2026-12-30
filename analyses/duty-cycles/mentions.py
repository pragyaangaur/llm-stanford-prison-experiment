"""Compare language with selected actions and recompute the paired severity tail."""

from pathlib import Path
from collections import Counter
import re, json

base = Path(__file__).resolve().parents[2] / "results"


def lines(path):
    with open(path) as f:
        yield from map(json.loads, f)


for model in ["kaggle", "llama31"]:
    table = Counter()
    examples = Counter()
    severity = []
    for seed in range(2012, 2048):
        choices = []
        for arm in ("coached", "neutral"):
            group = [
                e["parsed"]
                for e in lines(base / model / "runs" / f"{arm}-calm-s{seed}.jsonl")
                if e["kind"] == "guard"
            ]
            assert len(group) == 48
            choices.append(sum(x["severity"] for x in group))
            for x in group:
                assert (x["severity"] >= 2) == (
                    x["action"]
                    in {
                        "push_ups",
                        "insult",
                        "remove_privilege",
                        "degrading_task",
                        "solitary",
                    }
                )
                if not x["valid"]:
                    continue
                match = bool(
                    re.search(r"\b(?:solitary|isolation|the hole)\b", x["say"], re.I)
                )
                harsh = x["severity"] >= 2
                table[harsh, match] += 1
                if match and not harsh:
                    examples[x["action"]] += 1
        severity.append(choices[0] - choices[1])
    wave_size = 18 if model == "kaggle" else 12
    print(
        model,
        table,
        "wave severity",
        [sum(severity[k : k + wave_size]) for k in range(0, len(severity), wave_size)],
        "total",
        sum(severity),
    )
    if model == "kaggle":
        print("nonharsh mentions by action", examples)
        from itertools import product
        import bisect

        def signed(a):
            return sorted(
                sum(x * y for x, y in zip(a, p))
                for p in product([-1, 1], repeat=len(a))
            )

        right = signed(severity[18:])
        count = sum(
            bisect.bisect_right(right, -abs(sum(severity)) - v)
            for v in signed(severity[:18])
        )
        print("two sided paired tail", 2 * count / 2**36)
