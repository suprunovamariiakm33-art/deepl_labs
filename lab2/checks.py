"""Пункт 3: незалежна перевірка швидкого пошуку порога прямим перебором.

Повільний варіант НЕ використовує жодної функції з threshold.py: власний
список кандидатів (множина Python + inf), власний підрахунок за правилом
s_i >= t окремо для кожного кандидата, власне правило нічиєї.

    python checks.py          # друкує таблиці A/B/C і пише results/checks/
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import threshold as fast

LAB_DIR = Path(__file__).resolve().parent

SETS = {
    "A": ([0.9, 0.7, 0.7, 0.4, 0.2, 0.1], [0, 1, 0, 1, 0, 0]),
    "B": ([0.9, 0.6, 0.3], [0, 0, 0]),
    "C": ([0.8] + [0.5] * 11 + [0.2], [1, 1] + [0] * 10 + [0]),
}
PURPOSE = {
    "A": "рівні оцінки 0.7 з різними мітками -> однаковий прогноз",
    "B": "немає позитивних міток -> мінімум лише на +inf",
    "C": "нічия C=10 на порогах 0.5 і 0.8 -> вибір більшого",
}


# ---------------------------------------------------------------- повільно
def slow_candidates(scores) -> list[float]:
    return sorted(set(float(v) for v in scores)) + [math.inf]


def slow_table(scores, labels) -> pd.DataFrame:
    """Для кожного кандидата окремий прохід по всіх прикладах: O(n*m)."""
    rows = []
    for t in slow_candidates(scores):
        tp = fp = fn = tn = 0
        for s, y in zip(scores, labels):
            predicted_fraud = float(s) >= t
            if predicted_fraud and y == 1:
                tp += 1
            elif predicted_fraud and y == 0:
                fp += 1
            elif not predicted_fraud and y == 1:
                fn += 1
            else:
                tn += 1
        rows.append({"threshold": t, "TP": tp, "FP": fp, "FN": fn, "TN": tn, "C": 10 * fn + fp})
    return pd.DataFrame(rows)


def slow_best(table: pd.DataFrame) -> float:
    best_t, best_c = None, None
    for t, c in zip(table["threshold"], table["C"]):
        if best_c is None or c < best_c or (c == best_c and t > best_t):
            best_t, best_c = t, c
    return best_t


def direct_numpy_table(scores, labels) -> pd.DataFrame:
    """Те саме, що slow_table, але векторизовано по прикладах (для великої вибірки).

    Кандидати - np.unique + inf; для КОЖНОГО кандидата окремо рахується
    маска s >= t по всій вибірці (O(n*m)), кумулятивні суми не використовуються.
    """
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels).astype(bool)
    cands = np.r_[np.unique(s), np.inf]
    out = np.empty((len(cands), 4), dtype=np.int64)
    for k, t in enumerate(cands):
        pred = s >= t
        tp = np.count_nonzero(pred & y)
        fp = np.count_nonzero(pred & ~y)
        out[k] = (tp, fp, y.sum() - tp, (~y).sum() - fp)
    df = pd.DataFrame(out, columns=["TP", "FP", "FN", "TN"])
    df.insert(0, "threshold", cands)
    df["C"] = 10 * df["FN"] + df["FP"]
    return df


# ---------------------------------------------------------------- порівняння
def tables_equal(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    if len(a) != len(b):
        return False
    same_thr = np.array_equal(a["threshold"].to_numpy(np.float64), b["threshold"].to_numpy(np.float64))
    same_cnt = all(np.array_equal(a[c].to_numpy(np.int64), b[c].to_numpy(np.int64))
                   for c in ("TP", "FP", "FN", "TN", "C"))
    return same_thr and same_cnt


def run_small_sets(out_dir: Path | None = None) -> pd.DataFrame:
    summary = []
    for name, (s, y) in SETS.items():
        slow = slow_table(s, y)
        t_slow = slow_best(slow)
        fast_tab, best = fast.search(y, s)
        t_fast = float(best["threshold"])
        ok = tables_equal(slow, fast_tab) and t_slow == t_fast
        c_min = int(slow["C"].min())
        n_min = int((slow["C"] == c_min).sum())
        summary.append({"set": name, "n": len(s), "candidates": len(slow), "t_fast": t_fast,
                        "t_slow": t_slow, "C_min": c_min, "n_minima": n_min,
                        "tables_equal": tables_equal(slow, fast_tab), "passed": ok,
                        "checks": PURPOSE[name]})
        if out_dir is not None:
            slow.to_csv(out_dir / f"check_{name}_slow.csv", index=False)
            fast_tab.to_csv(out_dir / f"check_{name}_fast.csv", index=False)
    return pd.DataFrame(summary)


def run_random_sets(n_sets: int = 2000, seed: int = 123) -> dict:
    """Додатково: випадкові малі набори з великою кількістю рівних оцінок."""
    rng = np.random.default_rng(seed)
    failures = 0
    ties_seen = 0
    for _ in range(n_sets):
        n = int(rng.integers(1, 25))
        s = rng.integers(0, 6, size=n) / 5.0          # лише 6 різних значень -> багато нічиїх
        y = (rng.random(n) < rng.random()).astype(int)
        slow = slow_table(s.tolist(), y.tolist())
        fast_tab, best = fast.search(y, s)
        ties_seen += int((slow["C"] == slow["C"].min()).sum() > 1)
        if not (tables_equal(slow, fast_tab) and slow_best(slow) == float(best["threshold"])):
            failures += 1
    return {"random_sets": n_sets, "seed": seed, "sets_with_tied_minimum": ties_seen,
            "failures": failures}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    out = LAB_DIR / "results" / "checks"
    out.mkdir(parents=True, exist_ok=True)
    summary = run_small_sets(out)
    for name in SETS:
        print(f"\nНабір {name}: {PURPOSE[name]}")
        print(pd.read_csv(out / f"check_{name}_slow.csv").to_string(index=False))
    print()
    print(summary.drop(columns="checks").to_string(index=False))
    print(run_random_sets())


if __name__ == "__main__":
    main()
