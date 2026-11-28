"""Модель ЛР3, експорт в ONNX, сесії ONNX Runtime, квантизація і діапазони каналів ваг."""
from __future__ import annotations

import time
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torchvision
from onnx import numpy_helper
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
                                      quant_pre_process, quantize_static)

from data import CLASSES

INPUT_NAME = "input"
OUTPUT_NAME = "logits"
OPSET = 17
EVAL_BS = 64


# --------------------------------------------------------------------------- модель
def load_model(path: Path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    assert list(ck["classes"]) == CLASSES, ck["classes"]
    model = torchvision.models.resnet18(weights=None)
    model.fc = torch.nn.Linear(512, 6)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    meta = {k: ck[k] for k in ("regime", "seed", "classes", "img_size")}
    return model, meta


@torch.no_grad()
def torch_logits(model, x: np.ndarray) -> np.ndarray:
    model.eval()
    return np.concatenate([model(torch.from_numpy(x[i:i + EVAL_BS])).numpy()
                           for i in range(0, len(x), EVAL_BS)])


def export_onnx(model, img_size: int, path: Path) -> float:
    """torch.onnx.export (TorchScript-експортер), opset 17, змінний розмір пакета. Повертає час, с."""
    model.eval()
    dummy = torch.zeros(1, 3, img_size, img_size)
    t0 = time.perf_counter()
    torch.onnx.export(model, (dummy,), str(path), dynamo=False, opset_version=OPSET,
                      input_names=[INPUT_NAME], output_names=[OUTPUT_NAME],
                      dynamic_axes={INPUT_NAME: {0: "batch"}, OUTPUT_NAME: {0: "batch"}})
    return time.perf_counter() - t0


def op_counts(path: Path) -> dict:
    return dict(Counter(n.op_type for n in onnx.load(str(path)).graph.node))


# --------------------------------------------------------------------------- сесії
def make_session(path: Path) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    # рівень оптимізації графа не змінюється (за замовчуванням ORT_ENABLE_ALL)
    return ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])


def onnx_logits(sess: ort.InferenceSession, x: np.ndarray) -> np.ndarray:
    return np.concatenate([sess.run([OUTPUT_NAME], {INPUT_NAME: x[i:i + EVAL_BS]})[0]
                           for i in range(0, len(x), EVAL_BS)])


# --------------------------------------------------------------------------- квантизація
class CalibReader(CalibrationDataReader):
    """Подає калібрувальні зображення по одному, форма (1, 3, H, W)."""

    def __init__(self, images: np.ndarray):
        self.images = images
        self.i = 0

    def get_next(self):
        if self.i >= len(self.images):
            return None
        x = self.images[self.i:self.i + 1]
        self.i += 1
        return {INPUT_NAME: x}

    def rewind(self):
        self.i = 0


def preprocess(fp32: Path, prep: Path) -> float:
    t0 = time.perf_counter()
    quant_pre_process(str(fp32), str(prep), skip_symbolic_shape=True)
    return time.perf_counter() - t0


def quantize(prep: Path, out: Path, calib_images: np.ndarray, per_channel: bool) -> float:
    """quantize_static із фіксованими параметрами умови; решта аргументів за замовчуванням."""
    t0 = time.perf_counter()
    quantize_static(str(prep), str(out), CalibReader(calib_images),
                    quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QUInt8,
                    weight_type=QuantType.QInt8,
                    per_channel=per_channel,
                    calibrate_method=CalibrationMethod.MinMax)
    return time.perf_counter() - t0


# --------------------------------------------------------------------------- діапазони каналів
def conv_channel_ranges(path: Path) -> list[dict]:
    """Для кожного Conv: alpha_c = max|w| по вихідному каналу, r = max_c alpha_c / median_c alpha_c."""
    g = onnx.load(str(path)).graph
    inits = {t.name: t for t in g.initializer}
    out = []
    for n in g.node:
        if n.op_type != "Conv":
            continue
        w = numpy_helper.to_array(inits[n.input[1]])
        assert w.ndim == 4, w.shape
        alpha = np.abs(w).reshape(w.shape[0], -1).max(axis=1)
        r = float(alpha.max() / np.median(alpha))
        out.append({"node": n.name, "weight": n.input[1], "shape": list(w.shape),
                    "alpha_max": float(alpha.max()), "alpha_median": float(np.median(alpha)),
                    "alpha_min": float(alpha.min()), "r": r, "log2_r_bits": float(np.log2(r)),
                    "alpha": alpha.astype(float).tolist()})
    return out


def file_mb(path: Path) -> float:
    return Path(path).stat().st_size / 1e6
