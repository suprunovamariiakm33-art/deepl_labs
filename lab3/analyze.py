"""Команда аналізу ЛР3.

1) перевірка SHA-256 split.csv у всіх семи журналах;
2) зі збережених журналів: таблиця запусків, криві, ефекти, перевірка вибору lab3_model.pt;
3) одноразова тестова оцінка lab3_model.pt на CPU: macro-F1, матриця плутанини, п'ять помилок.

    python analyze.py --data ../../data/intel
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torchvision
from PIL import Image
from sklearn.metrics import confusion_matrix, f1_score

import common as C

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

OUT: list[str] = []


def out(s: str = "") -> None:
    print(s, flush=True)
    OUT.append(s)


def load_records() -> dict:
    recs = {}
    for regime, seed in C.RUNS:
        d = C.RUNS_DIR / f"{regime}_seed{seed}"
        rj = json.loads((d / "run.json").read_text(encoding="utf-8"))
        rj["val_logits"] = np.load(d / "val_logits.npy")
        recs[(regime, seed)] = rj
    return recs


def check_hashes(recs: dict) -> str:
    cur = C.sha256_file(C.SPLIT_CSV)
    bad = {f"{r}_seed{s}": rj["split_sha256"] for (r, s), rj in recs.items() if rj["split_sha256"] != cur}
    if bad:
        raise SystemExit(f"ПОМИЛКА: хеш split.csv у журналах не збігається з поточним {cur}: {bad}")
    out(f"SHA-256 split.csv = {cur}: однаковий у всіх 7 журналах і збігається з поточним файлом.")
    return cur


def runs_table(recs: dict, y_val: np.ndarray) -> None:
    out("\n## 3. Сім запусків\n")
    out("| # | Режим | Зерно | Втрата train, епоха 8 | macro-F1 validation, епоха 8 | Час навчання, с |")
    out("|---|---|---|---|---|---|")
    for i, (r, s) in enumerate(C.RUNS, 1):
        rj = recs[(r, s)]
        f_logits = C.macro_f1(y_val, rj["val_logits"])
        assert rj["val_logits"].shape == (1498, 6)
        assert abs(f_logits - rj["final_val_macro_f1"]) < 1e-9, (r, s, f_logits)
        out(f"| {i} | {r} | {s} | {rj['train_loss'][-1]:.4f} | {rj['final_val_macro_f1']:.4f} | {rj['train_time_sec']:.0f} |")
    out("\n(macro-F1 з val_logits.npy перераховано і збігається з журналами.)")
    out("\nПо епохах (втрата train / macro-F1 validation):\n")
    out("| Запуск | " + " | ".join(f"е{e}" for e in range(1, 9)) + " |")
    out("|---|" + "---|" * 8)
    for r, s in C.RUNS:
        rj = recs[(r, s)]
        out(f"| {r}_seed{s} | " + " | ".join(f"{l:.3f} / {f:.3f}" for l, f in zip(rj["train_loss"], rj["val_macro_f1"])) + " |")


def curves_figure(recs: dict) -> None:
    colors = {"scratch": "#c0392b", "frozen": "#2471a3", "unfreeze": "#1e8449"}
    styles = {1: "-", 2: "--", 3: ":"}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6))
    ep = np.arange(1, 9)
    for (r, s), rj in recs.items():
        kw = dict(color=colors[r], ls=styles[s], marker="o", ms=3, label=f"{r} seed{s}")
        a1.plot(ep, rj["train_loss"], **kw)
        a2.plot(ep, rj["val_macro_f1"], **kw)
    a1.set(title="Втрата на train", xlabel="епоха", ylabel="CrossEntropy")
    a2.set(title="macro-F1 на validation", xlabel="епоха", ylabel="macro-F1", ylim=(0, 1))
    for a in (a1, a2):
        a.grid(alpha=0.3)
        a.set_xticks(ep)
    a2.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "curves.png", dpi=120)
    plt.close(fig)


def effects(recs: dict) -> dict:
    F = {k: v["final_val_macro_f1"] for k, v in recs.items()}
    fbar = {r: float(np.mean([F[(r, s)] for s in (1, 2, 3)])) for r in ("frozen", "unfreeze")}
    rng = {r: float(max(F[(r, s)] for s in (1, 2, 3)) - min(F[(r, s)] for s in (1, 2, 3))) for r in ("frozen", "unfreeze")}
    R = max(rng.values())
    d_pre = fbar["frozen"] - F[("scratch", 1)]
    d_unf = fbar["unfreeze"] - fbar["frozen"]
    verdict = lambda d: ("|Δ| > R: ефект вартий перевірки, але не доведений" if abs(d) > R
                         else "|Δ| ≤ R: різниця не відрізняється від розкиду")
    times = {r: float(np.mean([recs[(rr, s)]["train_time_sec"] for (rr, s) in C.RUNS if rr == r])) for r in C.REGIMES}
    out("\n## 4. Розклад ефектів\n")
    out("| Величина | Значення |")
    out("|---|---|")
    out(f"| F_scratch,1 | {F[('scratch', 1)]:.4f} |")
    out(f"| F̄_frozen, R_frozen | {fbar['frozen']:.4f}, {rng['frozen']:.4f} |")
    out(f"| F̄_unfreeze, R_unfreeze | {fbar['unfreeze']:.4f}, {rng['unfreeze']:.4f} |")
    out(f"| R = max(R_frozen, R_unfreeze) | {R:.4f} |")
    out(f"| Δpre = F̄_frozen − F_scratch,1 | {d_pre:+.4f} ({verdict(d_pre)}; |Δpre|/R = {abs(d_pre) / R:.1f}) |")
    out(f"| Δunf = F̄_unfreeze − F̄_frozen | {d_unf:+.4f} ({verdict(d_unf)}; |Δunf|/R = {abs(d_unf) / R:.2f}) |")
    out(f"| Δpre + Δunf = F̄_unfreeze − F_scratch,1 | {d_pre + d_unf:+.4f} |")
    out("\nСередній час навчання (8 епох, без validation), с: " +
        ", ".join(f"{r} {t:.0f}" for r, t in times.items()))
    return {"F": {f"{r}_seed{s}": v for (r, s), v in F.items()}, "Fbar": fbar, "range": rng, "R": R,
            "delta_pre": d_pre, "delta_unf": d_unf, "delta_total": d_pre + d_unf,
            "delta_pre_exceeds_R": abs(d_pre) > R, "delta_unf_exceeds_R": abs(d_unf) > R,
            "mean_train_time_sec": times}


def build_eval_model(sd: dict) -> nn.Module:
    m = torchvision.models.resnet18(weights=None)
    m.fc = nn.Linear(512, 6)
    m.load_state_dict(sd)
    return m.eval()


def check_selection(recs: dict, data: Path, rows: list[dict]) -> tuple[dict, nn.Module]:
    F = {k: v["final_val_macro_f1"] for k, v in recs.items()}
    means = {r: float(np.mean([F[(rr, s)] for (rr, s) in C.RUNS if rr == r])) for r in C.REGIMES}
    best_r = max(C.REGIMES, key=lambda r: means[r])
    best_s = max((s for (r, s) in C.RUNS if r == best_r), key=lambda s: (F[(best_r, s)], -s))
    ck = torch.load(C.MODEL_PATH, map_location="cpu", weights_only=True)
    assert set(ck) == {"state_dict", "regime", "seed", "classes", "img_size"}, set(ck)
    ok_meta = (ck["regime"] == best_r and ck["seed"] == best_s and list(ck["classes"]) == C.CLASSES
               and ck["img_size"] == C.IMG_SIZE)
    model = build_eval_model(ck["state_dict"])
    # ваги файлу мають відтворювати збережені логіти validation вибраного запуску
    val_ds = C.SplitDataset(data, rows, "validation", C.eval_transform())
    vlog = C.predict_logits(model, C.eval_loader(val_ds))
    diff = float(np.abs(vlog - recs[(best_r, best_s)]["val_logits"]).max())
    same_pred = bool((vlog.argmax(1) == recs[(best_r, best_s)]["val_logits"].argmax(1)).all())
    out("\n## 5. Вибір і тестова оцінка\n")
    out(f"Середні F̄ за режимами (scratch - єдине значення): " + ", ".join(f"{r} {v:.4f}" for r, v in means.items()))
    out(f"Правило вибору дає: {best_r} seed{best_s} (F = {F[(best_r, best_s)]:.4f}).")
    out(f"lab3_model.pt: regime={ck['regime']}, seed={ck['seed']}, img_size={ck['img_size']}, classes={ck['classes']}")
    out(f"Відповідність правилу вибору: {'так' if ok_meta else 'НІ'}; max|логіти val(lab3_model.pt) − val_logits.npy| = "
        f"{diff:.2e}, ті самі передбачення: {same_pred}")
    if not (ok_meta and same_pred and diff < 1e-3):
        raise SystemExit("ПОМИЛКА: lab3_model.pt не відповідає правилу вибору")
    return {"means": means, "selected": f"{best_r}_seed{best_s}", "F_selected": F[(best_r, best_s)],
            "val_logit_max_abs_diff": diff}, model


# ----------------------------------------------------------------------------- TEST (лише тут)
def test_evaluation(model: nn.Module, data: Path, rows: list[dict], f_sel: float) -> dict:
    torch.set_num_threads(torch.get_num_threads())
    test_ds = C.SplitDataset(data, rows, "test", C.eval_transform())
    assert len(test_ds) == 1502
    logits = C.predict_logits(model.cpu(), C.eval_loader(test_ds))
    y = test_ds.labels
    pred = logits.argmax(1)
    probs = torch.softmax(torch.from_numpy(logits), 1).numpy()
    f1 = float(f1_score(y, pred, average="macro"))
    acc = float((pred == y).mean())
    se = float(np.sqrt(acc * (1 - acc) / len(y)))
    cm = confusion_matrix(y, pred, labels=list(range(6)))
    per_class = f1_score(y, pred, average=None, labels=list(range(6)))
    np.save(C.RES_DIR / "test_logits.npy", logits.astype(np.float32))

    out(f"\nTest (n = {len(y)}, CPU): macro-F1 = {f1:.4f}, accuracy = {acc:.4f}, "
        f"SE(acc) = sqrt(p(1-p)/n) = {se:.4f}")
    out(f"macro-F1 validation вибраного запуску = {f_sel:.4f}; test − validation = {f1 - f_sel:+.4f}")
    out("\nF1 за класами на test: " + ", ".join(f"{c} {v:.3f}" for c, v in zip(C.CLASSES, per_class)))
    out("\nМатриця плутанини (рядки - справжній клас, стовпці - передбачений):\n")
    out("| справжній \\ передбачений | " + " | ".join(C.CLASSES) + " |")
    out("|---|" + "---|" * 6)
    for i, c in enumerate(C.CLASSES):
        out(f"| {c} | " + " | ".join(str(v) for v in cm[i]) + " |")

    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    im = ax.imshow(cm, cmap="Blues")
    for i in range(6):
        for j in range(6):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(range(6), C.CLASSES, rotation=35, ha="right")
    ax.set_yticks(range(6), C.CLASSES)
    ax.set_xlabel("передбачений клас")
    ax.set_ylabel("справжній клас")
    ax.set_title(f"Матриця плутанини, test (macro-F1 {f1:.4f})")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "confusion_matrix.png", dpi=120)
    plt.close(fig)

    # --- п'ять характерних помилок
    pairs = [(int(cm[i, j]), i, j) for i in range(6) for j in range(6) if i != j and cm[i, j] > 0]
    pairs.sort(key=lambda t: (-t[0], t[1], t[2]))
    files = np.array(test_ds.files)
    by_pair = {(i, j): sorted(files[(y == i) & (pred == j)].tolist()) for _, i, j in pairs}
    chosen = []
    rank = 0  # 0 - перший за іменем, 1 - другий, ...
    while len(chosen) < 5 and any(len(v) > rank for v in by_pair.values()):
        for _, i, j in pairs:
            if len(chosen) == 5:
                break
            if len(by_pair[(i, j)]) > rank:
                chosen.append((by_pair[(i, j)][rank], i, j))
        rank += 1
    err_rows = []
    out("\nП'ять характерних помилок:\n")
    out("| Файл | Справжній клас | Передбачений клас | Імовірність передбаченого класу | Кількість таких помилок у test |")
    out("|---|---|---|---|---|")
    idx_of = {f: k for k, f in enumerate(test_ds.files)}
    for f, i, j in chosen:
        k = idx_of[f]
        p = float(probs[k, j])
        err_rows.append({"file": f, "true": C.CLASSES[i], "pred": C.CLASSES[j], "prob": p, "count": int(cm[i, j])})
        out(f"| {f} | {C.CLASSES[i]} | {C.CLASSES[j]} | {p:.4f} | {int(cm[i, j])} |")
    fig, axes = plt.subplots(1, 5, figsize=(16, 4))
    for ax, e in zip(axes, err_rows):
        ax.imshow(test_ds.image(idx_of[e["file"]]))
        ax.set_title(f"{e['file']}\nсправжній: {e['true']}\nпередбачений: {e['pred']} ({e['prob']:.2f})", fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "errors.png", dpi=120)
    plt.close(fig)
    return {"macro_f1": f1, "accuracy": acc, "se_acc": se, "n": int(len(y)),
            "f1_per_class": dict(zip(C.CLASSES, map(float, per_class))),
            "confusion_matrix": cm.tolist(), "errors": err_rows, "test_minus_val": f1 - f_sel}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=C.DEFAULT_DATA,
                    help="тека з seg_train/ і seg_test/ набору Intel Image Classification")
    args = ap.parse_args()
    C.FIG_DIR.mkdir(exist_ok=True)
    C.RES_DIR.mkdir(exist_ok=True)
    rows = C.read_split()
    recs = load_records()
    split_hash = check_hashes(recs)
    y_val = np.array([C.CLASSES.index(r["label"]) for r in rows if r["part"] == "validation"])
    runs_table(recs, y_val)
    curves_figure(recs)
    eff = effects(recs)
    sel, model = check_selection(recs, args.data, rows)
    test = test_evaluation(model, args.data, rows, sel["F_selected"])
    res = {"split_sha256": split_hash, "effects": eff, "selection": sel, "test": test,
           "env": C.env_info(),
           "runs": {f"{r}_seed{s}": {"train_loss": recs[(r, s)]["train_loss"],
                                     "val_macro_f1": recs[(r, s)]["val_macro_f1"],
                                     "train_time_sec": recs[(r, s)]["train_time_sec"]} for r, s in C.RUNS}}
    (C.RES_DIR / "analysis.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    (C.RES_DIR / "analysis.md").write_text("\n".join(OUT) + "\n", encoding="utf-8")
    print("\nЗбережено results/analysis.json, results/analysis.md, figures/curves.png, "
          "figures/confusion_matrix.png, figures/errors.png")


if __name__ == "__main__":
    main()
