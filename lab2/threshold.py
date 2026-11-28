"""Правило рішення s >= t, матриця плутанини, вартість і швидкий пошук порога.

C(t) = 10 * FN(t) + FP(t)

Швидкий пошук: одне сортування O(n log n) + кумулятивні суми O(n), без
повторного проходу по вибірці для кожного порога.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

COST_FN = 10
COST_FP = 1
COLUMNS = ["threshold", "TP", "FP", "FN", "TN", "C"]


def cost(fn, fp):
    return COST_FN * fn + COST_FP * fp


def _check(y, s) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y)
    s = np.asarray(s, dtype=np.float64)  # float32 -> float64 без втрат
    if y.shape != s.shape or y.ndim != 1 or len(y) == 0:
        raise ValueError("y і s мають бути непорожніми 1D-масивами однакової довжини")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("мітки мають бути 0/1")
    if not np.isfinite(s).all():
        raise ValueError("оцінки мають бути скінченними")
    return y.astype(np.int64), s


def confusion_at(y, s, t: float) -> dict[str, int]:
    """Пряме застосування правила s_i >= t (для одного порога)."""
    y, s = _check(y, s)
    pred = s >= t
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    tn = int(np.sum(~pred & (y == 0)))
    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn, "C": int(cost(fn, fp))}


def precision_recall(tp: int, fp: int, fn: int) -> tuple[float | None, float | None]:
    """None, якщо знаменник нульовий (метрика не визначена)."""
    precision = tp / (tp + fp) if tp + fp > 0 else None
    recall = tp / (tp + fn) if tp + fn > 0 else None
    return precision, recall


def threshold_table(y, s) -> pd.DataFrame:
    """Усі кандидати: унікальні оцінки + (+inf), за зростанням порога.

    Сортуємо оцінки за спаданням. Для кандидата t = u (унікальне значення)
    позитивними є всі приклади з s >= u, тобто префікс відсортованого масиву
    до ОСТАННЬОГО входження u включно. Тому TP(u) і FP(u) - це кумулятивні
    суми на позиції кінця групи рівних оцінок: рівні оцінки отримують
    однаковий прогноз автоматично.
    """
    y, s = _check(y, s)
    n = len(y)
    n_pos = int(y.sum())
    n_neg = n - n_pos

    order = np.argsort(-s, kind="stable")          # O(n log n)
    s_desc = s[order]
    y_desc = y[order]
    tp_cum = np.cumsum(y_desc)                      # TP, якщо поріг на цій позиції
    fp_cum = np.cumsum(1 - y_desc)

    # кінець кожної групи рівних оцінок (останнє входження значення)
    group_end = np.flatnonzero(np.r_[s_desc[1:] != s_desc[:-1], True])
    thr = s_desc[group_end]
    tp = tp_cum[group_end]
    fp = fp_cum[group_end]

    # +inf: жодного позитивного прогнозу; додаємо на початок (найбільший поріг)
    thr = np.r_[np.inf, thr]
    tp = np.r_[0, tp]
    fp = np.r_[0, fp]
    fn = n_pos - tp
    tn = n_neg - fp

    table = pd.DataFrame({"threshold": thr, "TP": tp, "FP": fp, "FN": fn, "TN": tn,
                          "C": cost(fn, fp)})
    return table.iloc[::-1].reset_index(drop=True)  # за зростанням порога, +inf останній


def best_threshold(table: pd.DataFrame) -> pd.Series:
    """Мінімум C; серед кількох мінімумів - найбільший поріг."""
    c = table["C"].to_numpy()
    tied = np.flatnonzero(c == c.min())
    thr = table["threshold"].to_numpy()
    return table.iloc[tied[np.argmax(thr[tied])]]


def search(y, s) -> tuple[pd.DataFrame, pd.Series]:
    table = threshold_table(y, s)
    return table, best_threshold(table)
