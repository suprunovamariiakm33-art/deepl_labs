"""Протокол затримки (п. 5 умови).

Обидві сесії створено заздалегідь; вхід - один і той самий масив float32 (1, 3, H, W).
Три раунди; у кожному спершу FP32, потім INT8; для кожного варіанта 20 прогрівальних
викликів без запису, потім 100 вимірів. Вимір = один виклик sess.run між двома
зчитуваннями time.perf_counter() і нічого більше.
"""
from __future__ import annotations

import time

import numpy as np

ROUNDS = 3
WARMUP = 20
MEASURE = 100


def measure(sessions: dict, x: np.ndarray, input_name: str, output_name: str) -> dict:
    """sessions: впорядкований словник {варіант: InferenceSession}. Повертає виміри в мс."""
    feed = {input_name: x}
    outs = [output_name]
    times = {k: [[] for _ in range(ROUNDS)] for k in sessions}
    for r in range(ROUNDS):
        for name, sess in sessions.items():
            run = sess.run
            for _ in range(WARMUP):
                run(outs, feed)
            buf = times[name][r]
            for _ in range(MEASURE):
                t0 = time.perf_counter()
                run(outs, feed)
                t1 = time.perf_counter()
                buf.append((t1 - t0) * 1e3)
    return times


def summarize(times_ms: list[list[float]]) -> dict:
    allv = np.concatenate([np.asarray(t) for t in times_ms])
    p50_rounds = [float(np.percentile(t, 50)) for t in times_ms]
    return {
        "n": int(allv.size),
        "p50_ms": float(np.percentile(allv, 50)),
        "p95_ms": float(np.percentile(allv, 95)),
        "mean_ms": float(allv.mean()),
        "min_ms": float(allv.min()),
        "max_ms": float(allv.max()),
        "p50_rounds_ms": p50_rounds,
        "p95_rounds_ms": [float(np.percentile(t, 95)) for t in times_ms],
        "p50_rounds_range_ms": [min(p50_rounds), max(p50_rounds)],
    }


def intervals_disjoint(a: list[float], b: list[float]) -> bool:
    """Правило п. 5: відрізки [min, max] p50 за раундами не перетинаються."""
    return a[1] < b[0] or b[1] < a[0]
