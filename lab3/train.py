"""Команда навчання ЛР3: поділ -> перевірки пп. 1-2 -> сім запусків -> вибір -> lab3_model.pt.

Test тут НЕ завантажується і не використовується.

    python train.py --data ../../data/intel
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

import common as C


try:
    import sys as _s; _s.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def log(*a):
    print(*a, flush=True)


# --------------------------------------------------------------------------- 0. поділ
def stage_split(data: Path) -> list[dict]:
    rows = C.build_split(data)
    old_hash = C.sha256_file(C.SPLIT_CSV) if C.SPLIT_CSV.exists() else None
    C.write_split(rows)
    new_hash = C.sha256_file(C.SPLIT_CSV)
    if old_hash and old_hash != new_hash:
        log(f"УВАГА: split.csv змінився ({old_hash[:12]} -> {new_hash[:12]}); усі сім запусків треба перенавчити")
    rows = C.read_split()
    tab = C.split_table(rows)
    ok_all = True
    lines = ["| Клас | train | validation | test | Збіг з умовою |", "|---|---|---|---|---|"]
    for cls in C.CLASSES + ["Разом"]:
        cells, ok = [], True
        for p in C.PARTS:
            got = tab[cls][p]
            exp = C.CONTROL[cls][p]
            ok &= tuple(got) == tuple(exp)
            cells.append(f"{got[0]} / {got[1]:,}".replace(",", " "))
        ok_all &= ok
        lines.append(f"| {cls} | " + " | ".join(cells) + f" | {'так' if ok else 'НІ'} |")
    files_by_part = {p: {r['file'] for r in rows if r['part'] == p} for p in C.PARTS}
    overlap = {f"{a}&{b}": len(files_by_part[a] & files_by_part[b])
               for i, a in enumerate(C.PARTS) for b in C.PARTS[i + 1:]}
    unique_files = len({r["file"] for r in rows}) == len(rows)
    log("\n".join(lines))
    log(f"Усі клітинки збігаються: {ok_all}; перетини частин: {overlap}; імена унікальні: {unique_files}")
    log(f"SHA-256 split.csv: {new_hash}")
    C.RES_DIR.mkdir(exist_ok=True)
    (C.RES_DIR / "split_check.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    json.dump({"table": {c: {p: list(v) for p, v in d.items()} for c, d in tab.items()},
               "all_match": ok_all, "overlap": overlap, "unique_files": unique_files,
               "sha256": new_hash}, open(C.RES_DIR / "split_check.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    if not ok_all or any(overlap.values()):
        raise SystemExit("Поділ не збігається з контрольною таблицею - зупинка")
    return rows


# --------------------------------------------------------------------------- 1-2. перевірки
def numel(params) -> int:
    return sum(p.numel() for p in params)


def module_changes(before: dict, model: nn.Module) -> dict:
    after = model.state_dict()
    out = {}
    for m in C.TOP_MODULES:
        pnames = [n for n, _ in model.named_parameters() if n.split(".")[0] == m]
        bnames = [n for n, _ in model.named_buffers() if n.split(".")[0] == m]
        p_changed = any(not torch.equal(before[n], after[n]) for n in pnames)
        if bnames:
            b_changed = any(not torch.equal(before[n], after[n]) for n in bnames)
            b = "так" if b_changed else "ні"
        else:
            b = "немає BN"
        out[m] = {"params_changed": "так" if p_changed else "ні", "bn_stats_changed": b}
    return out


def expected_changes(regime: str, m: str, has_bn: bool) -> dict:
    frozen = m in C.EVAL_MODULES[regime]
    if frozen:
        return {"params_changed": "ні", "bn_stats_changed": "ні" if has_bn else "немає BN"}
    return {"params_changed": "так", "bn_stats_changed": "так" if has_bn else "немає BN"}


def five_steps(regime: str, train_ds, use_set_train_mode: bool = True):
    model, opt = C.build_model(regime, 1)
    before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if use_set_train_mode:
        C.set_train_mode(model, regime)
    else:
        model.train()
    crit = nn.CrossEntropyLoss()
    losses = []
    for step, (x, y) in enumerate(C.train_loader(train_ds)):
        if step == 5:
            break
        opt.zero_grad()
        loss = crit(model(x), y)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return model, before, losses


def save_batch_figure(train_ds) -> None:
    torch.manual_seed(0)
    x, y = next(iter(C.train_loader(train_ds)))
    mean = torch.tensor(C.MEAN).view(3, 1, 1)
    std = torch.tensor(C.STD).view(3, 1, 1)
    fig, axes = plt.subplots(4, 4, figsize=(9, 9.6))
    for i, ax in enumerate(axes.flat):
        img = (x[i] * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()
        ax.imshow(img)
        ax.set_title(C.CLASSES[int(y[i])], fontsize=10)
        ax.axis("off")
    fig.suptitle("Перші 16 зображень навчального пакета після перетворень (160x160, обернене нормування)", fontsize=10)
    fig.tight_layout()
    C.FIG_DIR.mkdir(exist_ok=True)
    fig.savefig(C.FIG_DIR / "train_batch.png", dpi=110)
    plt.close(fig)


def stage_checks(train_ds) -> dict:
    res: dict = {}
    save_batch_figure(train_ds)
    log("Рисунок пакета: figures/train_batch.png")

    # --- початкова втрата L0
    crit = nn.CrossEntropyLoss()
    res["L0"] = {"ln6": math.log(6)}
    for regime in ["scratch", "frozen"]:
        model, _ = C.build_model(regime, 1)
        C.set_train_mode(model, regime)
        x, y = next(iter(C.train_loader(train_ds)))
        with torch.no_grad():
            logits = model(x)
            l0 = crit(logits, y).item()
            probs = logits.softmax(1)
        res["L0"][regime] = {
            "L0": l0,
            "logit_std": float(logits.std()),
            "mean_max_prob": float(probs.max(1).values.mean()),
            "pred_counts": np.bincount(logits.argmax(1).numpy(), minlength=6).tolist(),
        }
        log(f"L0 {regime}: {l0:.4f} (ln 6 = {math.log(6):.4f}); std логітів {float(logits.std()):.3f}")

    # --- параметри й групи оптимізатора
    res["params"] = {}
    for regime in C.REGIMES:
        model, opt = C.build_model(regime, 1)
        total = numel(model.parameters())
        trainable = numel(p for p in model.parameters() if p.requires_grad)
        groups = [{"name": g["name"], "numel": numel(g["params"]), "lr": g["lr"],
                   "weight_decay": g["weight_decay"]} for g in opt.param_groups]
        frozen_in_opt = sum(1 for g in opt.param_groups for p in g["params"] if not p.requires_grad)
        ids_opt = {id(p) for g in opt.param_groups for p in g["params"]}
        ids_tr = {id(p) for p in model.parameters() if p.requires_grad}
        res["params"][regime] = {"total": total, "trainable": trainable, "groups": groups,
                                 "frozen_params_in_optimizer": frozen_in_opt,
                                 "optimizer_equals_trainable": ids_opt == ids_tr}
        log(f"{regime}: усього {total}, навчається {trainable}, групи {groups}, "
            f"requires_grad=False в оптимізаторі: {frozen_in_opt}")
    exp = {"scratch": 11179590, "frozen": 3078, "unfreeze": 8396806}
    res["params_match"] = all(res["params"][r]["trainable"] == exp[r] and res["params"][r]["total"] == 11179590
                              for r in C.REGIMES)

    # --- що змінюється за 5 кроків
    res["five_steps"] = {}
    all_ok = True
    for regime in ["frozen", "unfreeze"]:
        model, before, losses = five_steps(regime, train_ds, True)
        ch = module_changes(before, model)
        for m, d in ch.items():
            has_bn = d["bn_stats_changed"] != "немає BN"
            d["matches_expected"] = d == {**expected_changes(regime, m, has_bn)}
            all_ok &= d["matches_expected"]
            d["matches_expected"] = "так" if d["matches_expected"] else "НІ"
        res["five_steps"][regime] = {"modules": ch, "losses": losses}
        log(f"5 кроків {regime}: " + ", ".join(f"{m}: {d['params_changed']}/{d['bn_stats_changed']}/{d['matches_expected']}"
                                             for m, d in ch.items()))
    res["five_steps_all_match"] = all_ok

    # --- дослід із навмисною помилкою: frozen + model.train()
    model, before, losses_bug = five_steps("frozen", train_ds, False)
    ch = module_changes(before, model)
    sd = model.state_dict()
    rm = (sd["layer1.0.bn1.running_mean"] - before["layer1.0.bn1.running_mean"]).abs().max().item()
    rv = (sd["layer1.0.bn1.running_var"] - before["layer1.0.bn1.running_var"]).abs().max().item()
    # наскільки змінилися статистики у всьому кістяку
    per_bn = {}
    for name, mod in model.named_modules():
        if isinstance(mod, nn.BatchNorm2d):
            per_bn[name] = {
                "max_abs_d_running_mean": (sd[f"{name}.running_mean"] - before[f"{name}.running_mean"]).abs().max().item(),
                "max_abs_d_running_var": (sd[f"{name}.running_var"] - before[f"{name}.running_var"]).abs().max().item(),
            }
    res["bn_experiment"] = {
        "modules": ch,
        "layer1.0.bn1": {"max_abs_d_running_mean": rm, "max_abs_d_running_var": rv},
        "all_bn": per_bn,
        "losses_model_train": losses_bug,
        "losses_set_train_mode": res["five_steps"]["frozen"]["losses"],
    }
    log(f"BN-дослід: layer1.0.bn1 max|d running_mean| = {rm:.6f}, max|d running_var| = {rv:.6f}")
    log(f"  втрати 5 кроків: set_train_mode {np.round(res['five_steps']['frozen']['losses'], 4).tolist()} | "
        f"model.train() {np.round(losses_bug, 4).tolist()}")

    json.dump(res, open(C.RES_DIR / "checks.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    if not (res["params_match"] and all_ok):
        raise SystemExit("Перевірки режимів не збіглися з очікуваним - зупинка")
    return res


# --------------------------------------------------------------------------- 3. сім запусків
def stage_runs(train_ds, val_ds, only: list[str] | None) -> None:
    split_hash = C.sha256_file(C.SPLIT_CSV)
    for regime, seed in C.RUNS:
        tag = f"{regime}_seed{seed}"
        if only and tag not in only:
            continue
        run_dir = C.RUNS_DIR / tag
        if (run_dir / "run.json").exists() and (run_dir / "val_logits.npy").exists():
            rj = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
            if rj["split_sha256"] == split_hash:
                log(f"{tag}: вже готовий, пропускаю")
                continue
        log(f"=== {tag} ===")
        out = C.train_run(regime, seed, train_ds, val_ds, run_dir, log=log)
        h = out["hist"]
        logits = out["val_logits"]
        assert logits.shape == (1498, 6)
        np.save(run_dir / "val_logits.npy", logits.astype(np.float32))
        torch.save(out["model"].state_dict(), run_dir / "weights.pt")  # локально, не в репозиторій
        record = {
            "regime": regime, "seed": seed,
            "settings": C.settings(regime, seed),
            "git": C.git_info(),
            "split_sha256": split_hash,
            "env": C.env_info(),
            "train_loss": h["train_loss"],
            "val_macro_f1": h["val_macro_f1"],
            "final_val_macro_f1": h["val_macro_f1"][-1],
            "train_time_sec": float(sum(h["epoch_train_sec"])),
            "val_time_sec": float(sum(h["epoch_val_sec"])),
            "epoch_train_sec": h["epoch_train_sec"],
            "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        (run_dir / "run.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        (run_dir / "ckpt.pt").unlink(missing_ok=True)
        log(f"{tag}: F = {record['final_val_macro_f1']:.4f}, час навчання {record['train_time_sec']:.0f} c")


# --------------------------------------------------------------------------- 5. вибір
def select_run(records: dict) -> tuple[str, int, dict]:
    """Правило вибору за validation: режим з найбільшим F̄_r, у ньому запуск з найбільшим F_r,s."""
    means = {}
    for regime in C.REGIMES:
        vals = [records[(regime, s)] for (r, s) in C.RUNS if r == regime]
        means[regime] = float(np.mean(vals))
    best_regime = max(C.REGIMES, key=lambda r: means[r])
    seeds = [s for (r, s) in C.RUNS if r == best_regime]
    best_seed = max(seeds, key=lambda s: (records[(best_regime, s)], -s))
    return best_regime, best_seed, means


def stage_select() -> None:
    records = {}
    for regime, seed in C.RUNS:
        rj = json.loads((C.RUNS_DIR / f"{regime}_seed{seed}" / "run.json").read_text(encoding="utf-8"))
        records[(regime, seed)] = rj["final_val_macro_f1"]
    regime, seed, means = select_run(records)
    sd = torch.load(C.RUNS_DIR / f"{regime}_seed{seed}" / "weights.pt", map_location="cpu", weights_only=True)
    torch.save({"state_dict": sd, "regime": regime, "seed": seed, "classes": C.CLASSES, "img_size": C.IMG_SIZE},
               C.MODEL_PATH)
    log(f"Середні F за режимами: {means}; вибрано {regime} seed{seed} (F = {records[(regime, seed)]:.4f})")
    log(f"Збережено {C.MODEL_PATH.name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=C.DEFAULT_DATA,
                    help="тека з seg_train/ і seg_test/ набору Intel Image Classification")
    ap.add_argument("--threads", type=int, default=None, help="torch.set_num_threads")
    ap.add_argument("--stages", default="split,checks,runs,select")
    ap.add_argument("--only", default=None, help="напр. frozen_seed1,frozen_seed2 (лише для stage runs)")
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    stages = args.stages.split(",")
    C.RES_DIR.mkdir(exist_ok=True)

    rows = stage_split(args.data) if "split" in stages else C.read_split()
    train_ds = C.SplitDataset(args.data, rows, "train", C.train_transform())
    val_ds = C.SplitDataset(args.data, rows, "validation", C.eval_transform())
    assert len(train_ds) == 1200 and len(val_ds) == 1498
    if "checks" in stages:
        stage_checks(train_ds)
    if "runs" in stages:
        stage_runs(train_ds, val_ds, args.only.split(",") if args.only else None)
    if "select" in stages:
        stage_select()


if __name__ == "__main__":
    main()
