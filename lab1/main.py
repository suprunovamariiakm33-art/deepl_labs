"""ЛР1: ручний backprop у NumPy, звірка з PyTorch autograd і чисельна перевірка.

Запуск:
    python main.py            # правильна реалізація: пп. 1-3 (за замовчуванням)
    python main.py --bug      # п. 4: дослід без ділення dZ2 на N (+ figures/bug_vs_correct.png)

Код повернення 0, якщо всі перевірки пройдено (для --bug: якщо помилку виявлено).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from checks import (EPS, NAMES, TOL_NUM, TOL_TORCH, compare_with_torch, numeric_check)
from data import load_split
from mlp_numpy import backward, forward, init_params

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
FIG = HERE / "figures"
LABEL = {"loss": "Втрата", "W1": "Градієнт W1", "b1": "Градієнт b1",
         "W2": "Градієнт W2", "b2": "Градієнт b2"}


def yes(flag):
    return "так" if flag else "**ні**"


def setup():
    X_tr, y_tr, X_te, y_te, stats = load_split(seed=0)
    params = init_params(seed=0)
    return X_tr, y_tr, X_te, y_te, stats, params


def data_summary(X_tr, y_tr, X_te, y_te, stats):
    return {
        "n_train": int(len(y_tr)), "n_test": int(len(y_te)),
        "train_per_class": np.bincount(y_tr).tolist(), "test_per_class": np.bincount(y_te).tolist(),
        "train_mean_after": X_tr.mean(axis=0).tolist(), "train_std_after": X_tr.std(axis=0).tolist(),
        "feature_mean_train": stats["mean"].tolist(), "feature_std_train": stats["std"].tolist(),
        "first_train_idx": stats["train_idx"][:10].tolist(), "dtype": str(X_tr.dtype),
    }


def run_checks(buggy: bool):
    X_tr, y_tr, X_te, y_te, stats, params = setup()
    p0 = {k: v.copy() for k, v in params.items()}
    torch_res = compare_with_torch(params, X_tr, y_tr, buggy=buggy)
    num_rows = numeric_check(params, X_tr, y_tr, buggy=buggy)
    # Параметри не змінились між порівняннями (жодного оновлення ваг).
    unchanged = all(np.array_equal(p0[k], params[k]) for k in NAMES)
    return {
        "mode": "bug (dZ2 без /N)" if buggy else "correct",
        "data": data_summary(X_tr, y_tr, X_te, y_te, stats),
        "init": {k: params[k].tolist() for k in NAMES},
        "loss_numpy": torch_res["loss_numpy"], "loss_torch": torch_res["loss_torch"],
        "torch_rows": torch_res["rows"], "numeric_rows": num_rows,
        "params_unchanged": unchanged,
        "grad_shapes": {k: list(torch_res["grads_numpy"][k].shape) for k in NAMES},
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "torch": torch.__version__},
    }


def bug_analysis(r_bug):
    """Для п. 4: відношення помилкових градієнтів до правильних, інваріант sum(db2) і графік."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    X_tr, y_tr, _, _, _, params = setup()
    _, cache = forward(params, X_tr, y_tr)
    g_ok = backward(params, cache, buggy=False)
    g_bug = backward(params, cache, buggy=True)
    nz = {k: g_ok[k] != 0 for k in NAMES}
    ratios = np.concatenate([(g_bug[k][nz[k]] / g_ok[k][nz[k]]).ravel() for k in NAMES])
    res = {"ratio_min": float(ratios.min()), "ratio_max": float(ratios.max()),
           "n_nonzero": int(ratios.size), "n_zero": int(sum((~nz[k]).sum() for k in NAMES)),
           "sum_db2_correct": float(g_ok["b2"].sum()), "sum_db2_bug": float(g_bug["b2"].sum())}

    r_ok = run_checks(buggy=False)
    FIG.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    w = 0.38
    xs = np.arange(5)
    axes[0].bar(xs - w / 2, [max(x["max_abs_diff"], 1e-18) for x in r_ok["torch_rows"]], w, label="правильна")
    axes[0].bar(xs + w / 2, [max(x["max_abs_diff"], 1e-18) for x in r_bug["torch_rows"]], w, label="без /N")
    axes[0].axhline(TOL_TORCH, color="k", ls="--", lw=1, label="допуск 1e-12")
    axes[0].set_xticks(xs, [LABEL[x["name"]].replace("Градієнт ", "∇") for x in r_ok["torch_rows"]])
    axes[0].set_title("NumPy vs PyTorch: max |a − b|")
    axes[0].legend(fontsize=8)
    xs4 = np.arange(4)
    axes[1].bar(xs4 - w / 2, [x["abs_diff"] for x in r_ok["numeric_rows"]], w, label="правильна")
    axes[1].bar(xs4 + w / 2, [x["abs_diff"] for x in r_bug["numeric_rows"]], w, label="без /N")
    axes[1].axhline(TOL_NUM, color="k", ls="--", lw=1, label="допуск 1e-7")
    axes[1].set_xticks(xs4, [x["param"] for x in r_ok["numeric_rows"]])
    axes[1].set_title("Чисельна перевірка: |g_num − g_backward|")
    axes[1].legend(fontsize=8, loc="center left")
    for a in axes:
        a.set_yscale("log")
        a.grid(True, axis="y", which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "bug_vs_correct.png", dpi=130)
    plt.close(fig)
    return res


def to_markdown(r):
    out = [f"# Результати: {r['mode']}", "",
           f"Втрата NumPy: `{r['loss_numpy']:.17g}`  ",
           f"Втрата PyTorch: `{r['loss_torch']:.17g}`", "",
           f"## Звірка з PyTorch (критерій |a − b| ≤ {TOL_TORCH:g})", "",
           "| Величина | Максимальна абсолютна різниця NumPy / PyTorch | Перевірку пройдено |",
           "|---|---|---|"]
    for row in r["torch_rows"]:
        out.append(f"| {LABEL[row['name']]} | {row['max_abs_diff']:.3e} | {yes(row['passed'])} |")
    out += ["", f"## Чисельна перевірка (ε = {EPS:g}, критерій |g_num − g_manual| ≤ {TOL_NUM:g})", "",
            "| Параметр | Градієнт backward() | Чисельна похідна | Абсолютна різниця | Перевірку пройдено | Маски ReLU при ±ε незмінні |",
            "|---|---|---|---|---|---|"]
    for row in r["numeric_rows"]:
        out.append(f"| {row['param']} | {row['grad_backward']:.12e} | {row['grad_numeric']:.12e} | "
                   f"{row['abs_diff']:.3e} | {yes(row['passed'])} | {'так' if row['relu_masks_stable'] else 'ні'} |")
    out += ["", f"Параметри між порівняннями не змінювались: {'так' if r['params_unchanged'] else 'ні'}.",
            f"Форми градієнтів: {r['grad_shapes']}."]
    if "bug_analysis" in r:
        b = r["bug_analysis"]
        out += ["", "## Відношення помилкових градієнтів до правильних", "",
                f"Ненульових елементів: {b['n_nonzero']}, нульових: {b['n_zero']}; "
                f"відношення від {b['ratio_min']!r} до {b['ratio_max']!r}.  ",
                f"Σ∇b2: правильна {b['sum_db2_correct']:.3e}, без /N {b['sum_db2_bug']:.3e}."]
    out += ["", f"Версії: {r['versions']}.", ""]
    return "\n".join(out)


def save(r, stem):
    RES.mkdir(exist_ok=True)
    (RES / f"{stem}.json").write_text(json.dumps(r, indent=2, ensure_ascii=False), encoding="utf-8")
    (RES / f"{stem}.md").write_text(to_markdown(r), encoding="utf-8")


def main():
    # Консоль Windows (cp1251) не друкує символи на кшталт «−», тому явно UTF-8.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bug", action="store_true", help="дослід п. 4: прибрати ділення dZ2 на N")
    args = ap.parse_args()

    r = run_checks(buggy=args.bug)
    if args.bug:
        r["bug_analysis"] = bug_analysis(r)
    save(r, "bug" if args.bug else "correct")
    print(to_markdown(r))
    all_pass = all(x["passed"] for x in r["torch_rows"]) and all(x["passed"] for x in r["numeric_rows"])
    if args.bug:
        detected = not all_pass
        print(f"Помилку виявлено: {'так' if detected else 'ні'}")
        return 0 if detected else 1
    print(f"Усі перевірки пройдено: {'так' if all_pass else 'ні'}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
