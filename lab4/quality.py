"""Якість варіантів і парне порівняння з FP32 (тест знаку за b, c)."""
from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score


def macro_f1(y: np.ndarray, pred: np.ndarray) -> float:
    return float(f1_score(y, pred, average="macro", labels=list(range(6))))


def quality_row(y: np.ndarray, pred: np.ndarray, pred_fp32: np.ndarray) -> dict:
    """macro-F1, accuracy, згода з FP32, b, c, Δacc ± SE і вердикт за правилом |b-c| <= 2 sqrt(b+c)."""
    n = len(y)
    ok, ok32 = pred == y, pred_fp32 == y
    b = int(np.sum(ok & ~ok32))   # варіант правий, FP32 помиляється
    c = int(np.sum(~ok & ok32))   # навпаки
    acc, acc32 = float(ok.mean()), float(ok32.mean())
    se = math.sqrt(b + c) / n
    noise = abs(b - c) <= 2 * math.sqrt(b + c)
    if noise:
        verdict = "не відрізняється від шуму"
    else:
        verdict = "краща за FP32 понад шум" if b > c else "гірша за FP32 понад шум"
    return {
        "macro_f1": macro_f1(y, pred),
        "accuracy": acc,
        "agreement_with_fp32": float(np.mean(pred == pred_fp32)),
        "b": b, "c": c,
        "delta_acc": (b - c) / n,
        "delta_acc_check": acc - acc32,
        "se_delta_acc": se,
        "abs_b_minus_c": abs(b - c),
        "two_sqrt_b_plus_c": 2 * math.sqrt(b + c),
        "within_noise": noise,
        "verdict": verdict,
        "n_disagree": int(np.sum(pred != pred_fp32)),
        "confusion_matrix": confusion_matrix(y, pred, labels=list(range(6))).tolist(),
    }


def single_model_se(acc: float, n: int) -> float:
    """Стандартна похибка частки правильних відповідей однієї моделі sqrt(p(1-p)/n)."""
    return math.sqrt(acc * (1 - acc) / n)
