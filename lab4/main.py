"""ЛР4. FP32 проти INT8: експорт ResNet-18 з ЛР3 в ONNX, статична квантизація QDQ, якість, затримка.

Запуск (з теки lab4/):
    uv run python main.py --model ../lab3/lab3_model.pt --split ../lab3/split.csv --data ../../data/intel

Результат: lab4_results.json (усі числа пп. 1-5 і середовище), figures/*.png,
lab4_fp32.onnx, lab4_prep.onnx, lab4_int8.onnx, lab4_int8_per_tensor.onnx (не комітяться).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

import data as D
import envinfo
import latency as L
import onnx_utils as U
import plots
import quality as Q

LAB_DIR = Path(__file__).resolve().parent
# macro-F1 на test моделі lab3_model.pt (frozen, seed 3), lab3/results/analysis.json
LAB3_TEST_MACRO_F1 = 0.8892040654693513


def rel(p: Path) -> str:
    """Шлях відносно теки lab4 (без абсолютних шляхів у результатах)."""
    try:
        return Path(os.path.relpath(Path(p).resolve(), LAB_DIR)).as_posix()
    except ValueError:  # інший диск
        return Path(p).name


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, default=LAB_DIR / ".." / "lab3" / "lab3_model.pt")
    ap.add_argument("--split", type=Path, default=LAB_DIR / ".." / "lab3" / "split.csv")
    ap.add_argument("--data", type=Path, default=LAB_DIR / ".." / ".." / "data" / "intel",
                    help="тека з seg_train/ і seg_test/ набору Intel Image Classification")
    ap.add_argument("--onnx-dir", type=Path, default=LAB_DIR, help="куди писати .onnx")
    ap.add_argument("--out", type=Path, default=LAB_DIR / "lab4_results.json")
    ap.add_argument("--figures", type=Path, default=LAB_DIR / "figures")
    ap.add_argument("--skip-per-tensor", action="store_true", help="(налагодження) без досліду п. 4")
    ap.add_argument("--skip-latency", action="store_true", help="(налагодження) без вимірювання п. 5")
    args = ap.parse_args()
    args.onnx_dir.mkdir(parents=True, exist_ok=True)
    args.figures.mkdir(parents=True, exist_ok=True)
    f_fp32 = args.onnx_dir / "lab4_fp32.onnx"
    f_prep = args.onnx_dir / "lab4_prep.onnx"
    f_int8 = args.onnx_dir / "lab4_int8.onnx"
    f_pt = args.onnx_dir / "lab4_int8_per_tensor.onnx"

    res: dict = {"inputs": {"model": rel(args.model), "model_sha256": D.sha256_file(args.model),
                            "split": rel(args.split), "split_sha256": D.sha256_file(args.split),
                            "data": rel(args.data)}}
    res["environment"] = envinfo.env_info()
    print("Середовище:", res["environment"]["cpu"], res["environment"]["cpu_flags"], res["environment"]["os"])

    # ------------------------------------------------------------------ поділ і калібрувальна вибірка
    rows = D.read_split(args.split)
    res["split_check"] = D.split_check(rows)
    print("Контроль поділу:", res["split_check"])
    assert all(v["match"] for v in res["split_check"].values()), "поділ не збігається з контролем"
    calib = D.calibration_rows(rows)
    res["calibration_set"] = D.calibration_check(calib)
    res["calibration_set"]["files"] = [r["file"] for r in calib]
    print("Калібрувальна вибірка:", {k: v for k, v in res["calibration_set"].items() if k != "files"})
    assert res["calibration_set"]["match"], "калібрувальна вибірка не збігається з контролем"

    # ------------------------------------------------------------------ модель і дані
    model, meta = U.load_model(args.model)
    img = int(meta["img_size"])
    res["model"] = meta
    test_rows = D.part_rows(rows, "test")
    y = D.labels_of(test_rows)
    t0 = time.perf_counter()
    x_test = D.load_images(args.data, test_rows, img)
    x_cal = D.load_images(args.data, calib, img)
    print(f"Зображення: test {x_test.shape}, calib {x_cal.shape} ({time.perf_counter() - t0:.1f} c)")

    # ------------------------------------------------------------------ 1. експорт і перевірка
    t_export = U.export_onnx(model, img, f_fp32)
    z_torch = U.torch_logits(model, x_test)
    sess_fp32 = U.make_session(f_fp32)
    z_fp32 = U.onnx_logits(sess_fp32, x_test)
    ops = U.op_counts(f_fp32)
    p_torch, p_fp32 = z_torch.argmax(1), z_fp32.argmax(1)
    f1_torch, f1_fp32 = Q.macro_f1(y, p_torch), Q.macro_f1(y, p_fp32)
    exp = {
        "file": f_fp32.name, "file_mb": U.file_mb(f_fp32), "file_bytes": f_fp32.stat().st_size,
        "export_time_s": t_export, "opset": U.OPSET, "op_counts": ops,
        "n_conv": ops.get("Conv", 0), "n_batchnorm": ops.get("BatchNormalization", 0),
        "max_abs_logit_diff": float(np.abs(z_fp32 - z_torch).max()),
        "mean_abs_logit_diff": float(np.abs(z_fp32 - z_torch).mean()),
        "class_match": float(np.mean(p_torch == p_fp32)),
        "macro_f1_pytorch": f1_torch, "macro_f1_onnx_fp32": f1_fp32, "macro_f1_lab3_test": LAB3_TEST_MACRO_F1,
    }
    exp["checks"] = {
        "max_logit_diff_lt_1e-3": exp["max_abs_logit_diff"] < 1e-3,
        "class_match_is_1": exp["class_match"] == 1.0,
        "f1_pytorch_eq_onnx": f1_torch == f1_fp32,
        "f1_eq_lab3": abs(f1_torch - LAB3_TEST_MACRO_F1) < 1e-12,
        "conv_is_20": exp["n_conv"] == 20,
        "batchnorm_is_0": exp["n_batchnorm"] == 0,
    }
    res["export"] = exp
    print("1. Експорт:", {k: v for k, v in exp.items() if k != "op_counts"})
    assert all(exp["checks"].values()), exp["checks"]

    # ------------------------------------------------------------------ 2. калібрування й квантизація
    t_prep = U.preprocess(f_fp32, f_prep)
    t_q = U.quantize(f_prep, f_int8, x_cal, per_channel=True)
    res["quantization"] = {
        "pre_process": "quant_pre_process(fp32, prep, skip_symbolic_shape=True)",
        "quantize_static": {"quant_format": "QDQ", "activation_type": "QUInt8", "weight_type": "QInt8",
                            "per_channel": True, "calibrate_method": "MinMax", "other_args": "default",
                            "calibration_reader": "200 images of train, one by one (1,3,H,W)"},
        "pre_process_time_s": t_prep, "quantize_time_s": t_q,
        "prep_file_mb": U.file_mb(f_prep),
        "int8_file": f_int8.name, "int8_file_mb": U.file_mb(f_int8), "int8_file_bytes": f_int8.stat().st_size,
        "int8_op_counts": U.op_counts(f_int8),
    }
    print(f"2. Підготовка {t_prep:.2f} c, квантизація {t_q:.2f} c, INT8 {U.file_mb(f_int8):.2f} МБ")

    # ------------------------------------------------------------------ 3. якість
    sess_int8 = U.make_session(f_int8)
    z_int8 = U.onnx_logits(sess_int8, x_test)
    p_int8 = z_int8.argmax(1)
    q_fp32 = Q.quality_row(y, p_fp32, p_fp32)
    q_int8 = Q.quality_row(y, p_int8, p_fp32)
    q_int8["max_abs_logit_diff_vs_fp32"] = float(np.abs(z_int8 - z_fp32).max())
    q_int8["disagree_files"] = [{"file": test_rows[i]["file"], "label": test_rows[i]["label"],
                                 "fp32": D.CLASSES[p_fp32[i]], "int8": D.CLASSES[p_int8[i]]}
                                for i in np.flatnonzero(p_int8 != p_fp32)]
    n = len(y)
    se_single = Q.single_model_se(q_fp32["accuracy"], n)
    res["quality"] = {"n_test": n, "FP32": q_fp32, "INT8": q_int8,
                      "se_single_model_acc_fp32": se_single,
                      "se_ratio_single_over_paired": se_single / q_int8["se_delta_acc"]
                      if q_int8["se_delta_acc"] > 0 else None}
    print("3. Якість INT8:", {k: v for k, v in q_int8.items() if k not in ("confusion_matrix", "disagree_files")})

    # ------------------------------------------------------------------ 4. діапазони каналів і потензорні ваги
    ranges = U.conv_channel_ranges(f_fp32)
    rs = np.array([d["r"] for d in ranges])
    top3 = sorted(ranges, key=lambda d: -d["r"])[:3]
    res["channel_ranges"] = {
        "n_conv": len(ranges),
        "top3": [{"node": d["node"], "r": d["r"], "log2_r_bits": d["log2_r_bits"]} for d in top3],
        "median_r": float(np.median(rs)), "median_log2_r_bits": float(np.log2(np.median(rs))),
        "per_conv": [{k: v for k, v in d.items() if k != "alpha"} for d in ranges],
    }
    print("4. Діапазони:", res["channel_ranges"]["top3"], "медіана", res["channel_ranges"]["median_r"])
    plots.plot_channel_ranges(ranges, args.figures / "channel_ranges.png")

    if not args.skip_per_tensor:
        t_qpt = U.quantize(f_prep, f_pt, x_cal, per_channel=False)
        sess_pt = U.make_session(f_pt)
        z_pt = U.onnx_logits(sess_pt, x_test)
        p_pt = z_pt.argmax(1)
        q_pt = Q.quality_row(y, p_pt, p_fp32)
        q_pt["max_abs_logit_diff_vs_fp32"] = float(np.abs(z_pt - z_fp32).max())
        # пари (INT8 per-channel, INT8 per-tensor) - чи міняються ті самі зображення
        q_pt["agreement_with_int8_per_channel"] = float(np.mean(p_pt == p_int8))
        q_pt["disagree_files"] = [{"file": test_rows[i]["file"], "label": test_rows[i]["label"],
                                   "fp32": D.CLASSES[p_fp32[i]], "int8_per_tensor": D.CLASSES[p_pt[i]]}
                                  for i in np.flatnonzero(p_pt != p_fp32)]
        res["quality"]["INT8_per_tensor"] = q_pt
        res["per_tensor_experiment"] = {"file": f_pt.name, "file_mb": U.file_mb(f_pt), "quantize_time_s": t_qpt,
                                        "per_channel": False}
        print("4. Per-tensor:", {k: v for k, v in q_pt.items() if k not in ("confusion_matrix", "disagree_files")})
        del sess_pt

    # ------------------------------------------------------------------ 5. затримка
    if not args.skip_latency:
        x1 = np.ascontiguousarray(x_test[:1])  # перше зображення test у порядку split.csv
        assert x1.shape == (1, 3, img, img) and x1.dtype == np.float32
        # звільнити пам'ять, щоб не заважати вимірюванню
        del x_test, x_cal, z_torch, model
        gc.collect()
        sessions = {"FP32": sess_fp32, "INT8": sess_int8}
        print("5. Затримка: 3 раунди x (20 прогрівальних + 100 вимірів) на варіант...")
        times = L.measure(sessions, x1, U.INPUT_NAME, U.OUTPUT_NAME)
        summ = {k: L.summarize(v) for k, v in times.items()}
        for k, f in (("FP32", f_fp32), ("INT8", f_int8)):
            summ[k]["file_mb"] = U.file_mb(f)
        measured = L.intervals_disjoint(summ["FP32"]["p50_rounds_range_ms"], summ["INT8"]["p50_rounds_range_ms"])
        res["latency"] = {
            "protocol": {"batch_size": 1, "threads": 1, "rounds": L.ROUNDS, "warmup_per_round": L.WARMUP,
                         "measurements_per_round": L.MEASURE, "order_in_round": list(sessions),
                         "input": "first test image in split.csv order, float32 (1,3,160,160)",
                         "timer": "time.perf_counter() around a single sess.run"},
            "FP32": summ["FP32"], "INT8": summ["INT8"],
            "speedup_p50": summ["FP32"]["p50_ms"] / summ["INT8"]["p50_ms"],
            "speedup_p95": summ["FP32"]["p95_ms"] / summ["INT8"]["p95_ms"],
            "size_ratio": summ["FP32"]["file_mb"] / summ["INT8"]["file_mb"],
            "p50_round_intervals_disjoint": measured,
            "verdict": "зміну затримки виміряно" if measured else "зміну затримки не виміряно (відрізки перетинаються)",
            "raw_ms": times,
        }
        print("5.", {k: (summ[k]["p50_ms"], summ[k]["p95_ms"], summ[k]["p50_rounds_ms"]) for k in summ},
              "прискорення", res["latency"]["speedup_p50"], res["latency"]["verdict"])
        plots.plot_latency(times, summ, args.figures / "latency.png")

    res["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2,
                  default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print("Записано", rel(args.out))


if __name__ == "__main__":
    main()
