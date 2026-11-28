"""Графіки ЛР4: затримка за раундами та діапазони каналів ваг згорток."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = {"FP32": "#3b6ea8", "INT8": "#d9822b"}


def plot_latency(times: dict, summary: dict, path: Path) -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [2.2, 1]})
    x0 = 0
    for r in range(3):
        for name in times:
            t = np.asarray(times[name][r])
            xs = np.arange(x0, x0 + len(t))
            a.plot(xs, t, ".", ms=3, color=COLORS[name], label=name if r == 0 else None)
            a.hlines(np.median(t), xs[0], xs[-1], color="k", lw=1)
            x0 += len(t) + 20
    a.set_xlabel("вимір (раунди 1-3: FP32, потім INT8; розриви = прогрів)")
    a.set_ylabel("затримка, мс")
    a.set_title("Кожен вимір sess.run, B = 1, 1 потік (чорні лінії - p50 блоку)")
    a.legend()
    a.grid(alpha=0.3)
    data = [np.concatenate(times[n]) for n in times]
    b.boxplot(data, whis=(5, 95), showfliers=True, flierprops={"ms": 2})
    b.set_xticks(range(1, len(times) + 1), [f"{n}\np50 {summary[n]['p50_ms']:.2f}\np95 {summary[n]['p95_ms']:.2f}"
                                             for n in times])
    b.set_ylabel("затримка, мс")
    b.set_title("Усі 300 вимірів (вуса p5-p95)")
    b.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_channel_ranges(ranges: list[dict], path: Path) -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.6, 1]})
    names = [d["node"].replace("/Conv", "").strip("/").replace("layer", "L").replace("/downsample/downsample.0", "/ds")
             for d in ranges]
    r = np.array([d["r"] for d in ranges])
    med = float(np.median(r))
    a.bar(range(len(r)), r, color="#3b6ea8")
    a.axhline(med, color="k", ls="--", lw=1, label=f"медіана r = {med:.2f} ({np.log2(med):.2f} біта)")
    a.set_xticks(range(len(r)), names, rotation=75, fontsize=7)
    a.set_ylabel(r"$r=\max_c\alpha_c/\mathrm{median}_c\alpha_c$")
    a.set_title("Відношення діапазонів каналів для 20 згорток (після злиття з BN)")
    a.legend()
    a.grid(alpha=0.3, axis="y")
    top = sorted(ranges, key=lambda d: -d["r"])[:3]
    for d in top:
        al = np.sort(np.array(d["alpha"]))[::-1]
        b.semilogy(np.arange(len(al)) / (len(al) - 1), al, label=f"{d['node']} (r = {d['r']:.2f})")
    dead = {d["node"]: int(np.sum(np.array(d["alpha"]) < 1e-6)) for d in top}
    note = "; ".join(f"{k}: {v} канал(ів) з max|w| < 1e-6" for k, v in dead.items() if v)
    b.set_ylim(1e-3, None)
    if note:
        b.text(0.02, 0.03, note + " (нижче осі)", transform=b.transAxes, fontsize=7)
    b.set_xlabel("ранг каналу (частка, за спаданням)")
    b.set_ylabel(r"$\alpha_c=\max|w|$ каналу")
    b.set_title("Три згортки з найбільшим r")
    b.legend(fontsize=7)
    b.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
