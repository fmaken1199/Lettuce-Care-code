"""Paired significance tests reported in the manuscript (Section 4.3-4.4).

Reads the saved per-image internal-test predictions and reports:
  * exact two-sided McNemar tests on per-image correctness, and
  * a class-stratified bootstrap 95% interval for the macro-F1 difference
    between the selected application checkpoint and the selected baseline.

Usage (from the repository root):
    python experiments/analysis/significance_tests.py
"""
import csv
import random
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results" / "b0_followup_combinations" / "final_test"


def load(key, seed):
    with open(ROOT / key / f"seed_{seed}" / "test_predictions.csv", encoding="utf-8") as f:
        return {r["relative_path"]: (r["true_class"], r["predicted_class"]) for r in csv.DictReader(f)}


def mcnemar(a, b):
    assert a.keys() == b.keys(), "prediction files must cover the same images"
    only_a = sum(1 for k in a if a[k][0] == a[k][1] and b[k][0] != b[k][1])
    only_b = sum(1 for k in a if a[k][0] != a[k][1] and b[k][0] == b[k][1])
    n, m = only_a + only_b, min(only_a, only_b)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(m + 1)) / 2 ** n) if n else 1.0
    return only_a, only_b, p


def macro_f1(d, keys):
    classes = sorted({d[k][0] for k in keys})
    scores = []
    for c in classes:
        tp = sum(1 for k in keys if d[k][0] == c and d[k][1] == c)
        fp = sum(1 for k in keys if d[k][0] != c and d[k][1] == c)
        fn = sum(1 for k in keys if d[k][0] == c and d[k][1] != c)
        scores.append(0.0 if 2 * tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn))
    return sum(scores) / len(scores)


def bootstrap(a, b, resamples=2000, seed=0):
    rng = random.Random(seed)
    by_class = {}
    for k in a:
        by_class.setdefault(a[k][0], []).append(k)
    diffs = []
    for _ in range(resamples):
        sample = [rng.choice(v) for v in by_class.values() for _ in v]
        diffs.append(macro_f1(a, sample) - macro_f1(b, sample))
    diffs.sort()
    keys = list(a)
    return macro_f1(a, keys) - macro_f1(b, keys), diffs[int(0.025 * resamples)], diffs[int(0.975 * resamples) - 1]


if __name__ == "__main__":
    proposed, baseline = load("noerase_crt_balanced", 42), load("ce_control", 123)
    a, b, p = mcnemar(proposed, baseline)
    print(f"Selected checkpoints (proposed seed 42 vs baseline seed 123): only proposed correct={a}, only baseline correct={b}, McNemar p={p:.4f}")
    d, lo, hi = bootstrap(proposed, baseline)
    print(f"  macro-F1 difference {100*d:.2f} pp, 95% stratified bootstrap interval [{100*lo:.2f}, {100*hi:.2f}] pp")
    for s in (42, 123, 2026):
        x = load("noerase_crt_balanced", s)
        a, b, p = mcnemar(x, load("ce_control", s))
        a2, b2, p2 = mcnemar(x, load("aug_no_erasing", s))
        print(f"Seed {s}: proposed vs CE baseline {a} vs {b} (p={p:.4f}); balanced vs original head {a2} vs {b2} (p={p2:.4f})")
