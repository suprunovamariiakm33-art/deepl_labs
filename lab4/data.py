"""Поділ із ЛР3, контрольні числа, калібрувальна вибірка й перетворення входу.

Перетворення збігається з eval-перетворенням ЛР3 (lab3/common.py):
Resize((img_size, img_size)) -> ToTensor() -> Normalize(ImageNet mean, std),
зображення відкриваються через Pillow з .convert("RGB").
"""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image
from torchvision import transforms as T

CLASSES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

# Контроль поділу з умови: (кількість, сума числових імен)
SPLIT_CONTROL = {"train": (1200, 11_993_084), "test": (1502, 33_351_444)}
# Контроль калібрувальної вибірки
CALIB_SIZE = 200
CALIB_CONTROL = {
    "count": 200,
    "name_sum": 1_921_470,
    "per_class": {"buildings": 40, "forest": 35, "glacier": 36, "mountain": 33, "sea": 29, "street": 27},
}


def read_split(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def name_num(file: str) -> int:
    return int(Path(file).stem)


def part_rows(rows: list[dict], part: str) -> list[dict]:
    """Рядки однієї частини в порядку split.csv."""
    return [r for r in rows if r["part"] == part]


def split_check(rows: list[dict]) -> dict:
    out = {}
    for part, (n_exp, s_exp) in SPLIT_CONTROL.items():
        pr = part_rows(rows, part)
        n, s = len(pr), sum(name_num(r["file"]) for r in pr)
        out[part] = {"count": n, "name_sum": s, "expected_count": n_exp, "expected_name_sum": s_exp,
                     "match": n == n_exp and s == s_exp}
    return out


def calibration_rows(rows: list[dict]) -> list[dict]:
    """200 рядків train: сортування за іменем файлу як рядком, потім default_rng(0).permutation(1200)[:200]."""
    train = sorted(part_rows(rows, "train"), key=lambda r: r["file"])
    assert len(train) == 1200, len(train)
    idx = np.random.default_rng(0).permutation(len(train))[:CALIB_SIZE]
    return [train[i] for i in idx]


def calibration_check(calib: list[dict]) -> dict:
    per_class = {c: sum(r["label"] == c for r in calib) for c in CLASSES}
    out = {"count": len(calib), "name_sum": sum(name_num(r["file"]) for r in calib), "per_class": per_class}
    out["match"] = (out["count"] == CALIB_CONTROL["count"] and out["name_sum"] == CALIB_CONTROL["name_sum"]
                    and per_class == CALIB_CONTROL["per_class"])
    return out


def image_path(data_root: Path, row: dict) -> Path:
    sub = "seg_train/seg_train" if row["part"] == "train" else "seg_test/seg_test"
    return Path(data_root) / sub / row["label"] / row["file"]


def make_transform(img_size: int):
    return T.Compose([T.Resize((img_size, img_size)), T.ToTensor(), T.Normalize(MEAN, STD)])


def load_images(data_root: Path, rows: list[dict], img_size: int) -> np.ndarray:
    """Масив float32 форми (N, 3, img_size, img_size) у порядку rows."""
    tf = make_transform(img_size)
    out = np.empty((len(rows), 3, img_size, img_size), dtype=np.float32)
    for i, r in enumerate(rows):
        with Image.open(image_path(data_root, r)) as im:
            out[i] = tf(im.convert("RGB")).numpy()
    return out


def labels_of(rows: list[dict]) -> np.ndarray:
    return np.array([CLASSES.index(r["label"]) for r in rows], dtype=np.int64)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
