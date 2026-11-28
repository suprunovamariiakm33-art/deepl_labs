"""ЛР2, пункти 2-4: аналіз зі збережених прогнозів, без CSV і без навчання.

Прогнози створює стартовий код викладача (lab2_starter.py) і читаються його load_predictions.

    python analyze.py                      # читає results/predictions.npz
    python analyze.py --saved results_rerun

Порядок: validation (криві, таблиця кандидатів, t*) -> перевірки A/B/C
(якщо хоч одна не пройшла - test не відкривається) -> test з фіксованим t*.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             roc_auc_score, roc_curve)

import checks
import threshold as thr
from lab2_starter import load_predictions, split_summary

LAB_DIR = Path(__file__).resolve().parent
BLUE, ORANGE, AQUA, VIOLET, RED = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#e34948"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BOOTSTRAP = 1000


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED)


def fmt_t(t: float) -> str:
    return "+inf" if math.isinf(t) else repr(float(t))


def metrics_row(rule: str, t: float, c: dict) -> dict:
    p, r = thr.precision_recall(c["TP"], c["FP"], c["FN"])
    return {"rule": rule, "threshold": t, **c, "precision": p, "recall": r}


# --------------------------------------------------------------- пункт 2
def plot_curves(y, s, ops: dict, fig_dir: Path) -> dict:
    fpr, tpr, _ = roc_curve(y, s)
    prec, rec, _ = precision_recall_curve(y, s)
    auc = roc_auc_score(y, s)
    ap = average_precision_score(y, s)
    pi = y.mean()

    # ROC: лінійна шкала + той самий графік із логарифмічною FPR (одна вісь на панель)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, logx in zip(axes, (False, True)):
        ax.plot(fpr, tpr, color=BLUE, lw=2, label=f"модель, ROC-AUC = {auc:.4f}")
        ax.plot([1e-6 if logx else 0, 1], [1e-6 if logx else 0, 1], color=MUTED, lw=1, ls="--",
                label="випадкове ранжування")
        for (name, (f, r)), col in zip(ops.items(), (ORANGE, VIOLET)):
            ax.plot(f, r, "o", ms=8, color=col, mec="white", mew=1.5, label=name)
        if logx:
            ax.set_xscale("log")
            ax.set_xlim(1e-5, 1)
        style(ax, "ROC, validation" + (" (FPR у лог. шкалі)" if logx else ""),
              "FPR = FP / (FP + TN)", "TPR (recall) = TP / (TP + FN)")
        ax.legend(loc="lower right", frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(fig_dir / "roc_curve.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    ax.plot(rec, prec, color=BLUE, lw=2, drawstyle="steps-post", label=f"модель, AP = {ap:.4f}")
    ax.axhline(pi, color=MUTED, lw=1, ls="--", label=f"частка шахрайства π = {pi:.5f}")
    for (name, (f, r)), col in zip(ops.items(), (ORANGE, VIOLET)):
        n_neg = (y == 0).sum()
        tp, fp = r * y.sum(), f * n_neg
        ax.plot(r, tp / (tp + fp), "o", ms=8, color=col, mec="white", mew=1.5, label=name)
    ax.set_xlim(0, 1.01)
    ax.set_ylim(0, 1.02)
    style(ax, "Precision–recall, validation", "recall = TP / (TP + FN)", "precision = TP / (TP + FP)")
    ax.legend(loc="lower left", frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(fig_dir / "pr_curve.png", dpi=150)
    plt.close(fig)
    return {"roc_auc": auc, "average_precision": ap, "positive_fraction": pi}


def plot_cost(table: pd.DataFrame, t_star: float, fig_dir: Path) -> None:
    t = table["threshold"].to_numpy()[:-1]  # без +inf
    sub = table.iloc[:-1]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.step(t, sub["C"], where="pre", color=BLUE, lw=2, label="C(t) = 10·FN + FP")
    ax.step(t, 10 * sub["FN"], where="pre", color=ORANGE, lw=1.5, label="10·FN")
    ax.step(t, sub["FP"], where="pre", color=AQUA, lw=1.5, label="FP")
    ax.axhline(table["C"].iloc[-1], color=MUTED, lw=1, ls=":", label="усі негативні (+inf): C = 10·P")
    for x, name, col in ((t_star, "t*", VIOLET), (0.5, "0.5", MUTED), (1 / 11, "1/11", MUTED)):
        ax.axvline(x, color=col, lw=1, ls="--")
        ax.text(x, 1500, f" {name}", color=col, fontsize=9, va="top")
    ax.set_xscale("log")
    ax.set_xlim(1e-4, 1)
    ax.set_ylim(0, 1500)
    style(ax, "Вартість помилок на validation залежно від порога", "поріг t (лог. шкала)", "кількість / вартість")
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(fig_dir / "cost_curve.png", dpi=150)
    plt.close(fig)


def plot_scores(y, s, t_star, fig_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.2))
    bins = np.logspace(-12, 0, 61)
    clipped = np.clip(s.astype(np.float64), 1e-12, 1)
    ax.hist(clipped[y == 0], bins=bins, color=BLUE, alpha=0.75, label=f"легітимні (n={int((y == 0).sum())})")
    ax.hist(clipped[y == 1], bins=bins, color=ORANGE, alpha=0.9, label=f"шахрайство (n={int(y.sum())})")
    ax.axvline(t_star, color=VIOLET, lw=1.5, ls="--")
    ax.text(t_star, 0.97, " t*", color=VIOLET, va="top", transform=ax.get_xaxis_transform())
    ax.set_xscale("log")
    ax.set_yscale("log")
    style(ax, "Розподіл оцінок s на validation", "s = sigmoid(z) (лог. шкала, s < 1e-12 у першому кошику)",
          "кількість (лог.)")
    ax.legend(frameon=False, fontsize=9, loc="upper center")
    fig.tight_layout()
    fig.savefig(fig_dir / "score_hist.png", dpi=150)
    plt.close(fig)


def bootstrap_threshold(y, s, t_star, c_star, seed=0, b=BOOTSTRAP) -> dict:
    """Стійкість t* і оцінка оптимізму мінімуму (лише validation, test не чіпаємо).

    Для кожної бутстреп-вибірки: шукаємо t*_b на ній, потім рахуємо C(t*_b)
    на вихідній validation. Різниця C_orig(t*_b) - C_b(t*_b) - оптимізм
    вибору мінімуму на тій самій вибірці.
    """
    rng = np.random.default_rng(seed)
    n = len(y)
    ts, optimism, c_boot = [], [], []
    for _ in range(b):
        i = rng.integers(0, n, n)
        _, best = thr.search(y[i], s[i])
        tb = float(best["threshold"])
        ts.append(tb)
        c_boot.append(int(best["C"]))
        optimism.append(thr.confusion_at(y, s, tb)["C"] - int(best["C"]))
    ts = np.array(ts)
    q = np.quantile(ts, [0.05, 0.25, 0.5, 0.75, 0.95])
    return {"B": b, "seed": seed,
            "t_star_quantiles_5_25_50_75_95": q.tolist(),
            "share_equal_to_t_star": float(np.mean(ts == t_star)),
            "C_min_bootstrap_mean": float(np.mean(c_boot)),
            "optimism_mean": float(np.mean(optimism)),
            "optimism_q05_q95": np.quantile(optimism, [0.05, 0.95]).tolist()}


# --------------------------------------------------------------- пункт 4
def error_table(d, t_star: float, k: int = 5) -> tuple[pd.DataFrame, pd.DataFrame]:
    s = d["test_scores"].astype(np.float64)
    # стартер зберігає лише s = sigmoid(z); логіт відновлюємо як ln s - ln(1 - s) у float64
    with np.errstate(divide="ignore"):
        z = np.log(s) - np.log1p(-s)
    y = d["test_y"]
    pred = s >= t_star
    df = pd.DataFrame({"csv_row": d["test_row_ids"], "label": y, "score": s, "logit": z,
                       "amount": d["test_amount"], "pred": pred.astype(int)})
    df["error"] = np.where(pred & (y == 0), "FP", np.where(~pred & (y == 1), "FN", ""))
    df["s_minus_t"] = df["score"] - t_star
    df["logit_minus_logit_t"] = df["logit"] - math.log(t_star / (1 - t_star))
    df = df.sort_values("csv_row")
    first = pd.concat([df[df.error == "FP"].head(k), df[df.error == "FN"].head(k)])
    cols = ["csv_row", "error", "label", "score", "amount", "s_minus_t", "logit", "logit_minus_logit_t"]
    return first[cols].reset_index(drop=True), df


def group_stats(df: pd.DataFrame) -> pd.DataFrame:
    kind = np.select([(df.pred == 1) & (df.label == 1), df.error == "FP", df.error == "FN"],
                     ["TP", "FP", "FN"], "TN")
    g = df.assign(kind=kind).groupby("kind")
    out = pd.DataFrame({
        "n": g.size(),
        "amount_median": g.amount.median(),
        "amount_mean": g.amount.mean(),
        "amount_max": g.amount.max(),
        "abs_logit_dist_median": g.logit_minus_logit_t.apply(lambda v: v.abs().median()),
        "score_median": g.score.median(),
    })
    return out.reindex(["TP", "FP", "FN", "TN"])


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--saved", type=Path, default=LAB_DIR / "results", help="тека з predictions.npz")
    ap.add_argument("--figures", type=Path, default=LAB_DIR / "figures")
    ap.add_argument("--no-bootstrap", action="store_true", help="пропустити бутстреп (~1 хв)")
    args = ap.parse_args()
    res, fig_dir = args.saved, args.figures
    fig_dir.mkdir(parents=True, exist_ok=True)
    (res / "checks").mkdir(exist_ok=True)

    d = load_predictions(res)  # формат стартового коду викладача
    summary: dict = {}

    split = split_summary(d)
    print("Поділ:\n" + split.to_string(index=False))
    summary["split"] = split.to_dict(orient="records")

    # ---------------- пункт 2: validation
    yv, sv = d["validation_y"], d["validation_scores"]
    table, best = thr.search(yv, sv)
    t_star = float(best["threshold"])
    table.to_csv(res / "threshold_candidates.csv", index=False)  # float64 repr: без округлення

    # самоперевірки таблиці
    row_star = thr.confusion_at(yv, sv, t_star)
    assert row_star == {k: int(best[k]) for k in ("TP", "FP", "FN", "TN", "C")}
    reread = pd.read_csv(res / "threshold_candidates.csv", float_precision="round_trip")
    assert np.array_equal(reread["threshold"].to_numpy(), table["threshold"].to_numpy())
    full_direct = checks.direct_numpy_table(sv, yv)  # O(n*m) прямий перебір на всій validation
    direct_ok = checks.tables_equal(full_direct, table)
    print(f"Кандидатів: {len(table)}; прямий перебір на validation збігається: {direct_ok}")
    assert direct_ok

    rules = [metrics_row("Стандартний поріг", 0.5, thr.confusion_at(yv, sv, 0.5)),
             metrics_row("Мінімум вартості t*", t_star, row_star),
             metrics_row("Усі негативні", math.inf, thr.confusion_at(yv, sv, math.inf))]
    extra = [metrics_row("Теоретичний 1/11 (довідково)", 1 / 11, thr.confusion_at(yv, sv, 1 / 11)),
             metrics_row("Усі позитивні (min s)", float(sv.min()), thr.confusion_at(yv, sv, float(sv.min())))]
    val_rules = pd.DataFrame(rules + extra)
    val_rules.to_csv(res / "validation_rules.csv", index=False)
    print(val_rules.to_string(index=False))

    c_min = int(best["C"])
    minima = table[table["C"] == c_min]
    neighbours = table.iloc[max(best.name - 3, 0): best.name + 4]
    neighbours.to_csv(res / "t_star_neighbourhood.csv", index=False)
    print("Околиця t*:\n" + neighbours.to_string(index=False))

    n_neg, n_pos = int((yv == 0).sum()), int(yv.sum())
    ops = {f"t = 0.5": (rules[0]["FP"] / n_neg, rules[0]["TP"] / n_pos),
           f"t* = {t_star:.4f}": (rules[1]["FP"] / n_neg, rules[1]["TP"] / n_pos)}
    curves = plot_curves(yv, sv, ops, fig_dir)
    plot_cost(table, t_star, fig_dir)
    plot_scores(yv, sv, t_star, fig_dir)
    print(f"ROC-AUC = {curves['roc_auc']:.6f}, AP = {curves['average_precision']:.6f}")

    threshold_json = {"t_star": t_star, "t_star_float32_hex": np.float32(t_star).tobytes().hex(),
                      "rule": "fraud if s >= t_star", "cost": "C = 10*FN + FP",
                      "tie_break": "largest threshold among minima",
                      "validation": row_star, "n_candidates": len(table),
                      "n_thresholds_with_min_C": len(minima)}
    (res / "threshold.json").write_text(json.dumps(threshold_json, indent=2) + "\n", encoding="utf-8")
    summary.update({"validation_curves": curves, "threshold": threshold_json,
                    "validation_rules": val_rules.to_dict(orient="records")})

    if not args.no_bootstrap:
        boot = bootstrap_threshold(yv, sv.astype(np.float64), t_star, c_min)
        summary["bootstrap_validation"] = boot
        print("Бутстреп:", boot)

    # ---------------- пункт 3: перевірки (до test!)
    chk = checks.run_small_sets(res / "checks")
    rnd = checks.run_random_sets()
    chk.to_csv(res / "checks" / "summary.csv", index=False)
    print(chk.drop(columns="checks").to_string(index=False), "\n", rnd)
    summary["checks"] = {"small_sets": chk.to_dict(orient="records"), "random": rnd,
                         "full_validation_direct_equal": bool(direct_ok)}
    if not (chk["passed"].all() and rnd["failures"] == 0):
        sys.exit("Перевірки пошуку порога НЕ пройдено - test не оцінюємо.")

    # ---------------- пункт 4: test, поріг уже зафіксовано
    yt, st = d["test_y"], d["test_scores"]
    test_star = metrics_row("t* (з validation)", t_star, thr.confusion_at(yt, st, t_star))
    test_ref = [metrics_row("0.5 (довідково)", 0.5, thr.confusion_at(yt, st, 0.5)),
                metrics_row("+inf (довідково)", math.inf, thr.confusion_at(yt, st, math.inf))]
    test_df = pd.DataFrame([test_star] + test_ref)
    test_df.to_csv(res / "test_metrics.csv", index=False)
    print(test_df.to_string(index=False))

    first, all_test = error_table(d, t_star)
    first.to_csv(res / "test_errors.csv", index=False)
    stats = group_stats(all_test)
    stats.to_csv(res / "test_error_groups.csv")
    all_test[all_test.error != ""].to_csv(res / "test_all_errors.csv", index=False)
    print(first.to_string(index=False))
    print(stats.to_string())

    summary.update({"test": [test_star] + test_ref,
                    "test_errors_first5": first.to_dict(orient="records"),
                    "test_groups": stats.reset_index().to_dict(orient="records")})
    (res / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
        + "\n", encoding="utf-8")
    print(f"Готово: {res / 'summary.json'}")


if __name__ == "__main__":
    main()
