"""Спільний код ЛР3: поділ, дані, перетворення, модель, режими, цикл навчання.

Усі фіксовані налаштування умови зібрано в константах нижче; вони ж пишуться в run.json.
"""
from __future__ import annotations

import csv
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision
from PIL import Image
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

LAB_DIR = Path(__file__).resolve().parent
DEFAULT_DATA = LAB_DIR / ".." / ".." / "data" / "intel"
SPLIT_CSV = LAB_DIR / "split.csv"
RUNS_DIR = LAB_DIR / "runs"
FIG_DIR = LAB_DIR / "figures"
RES_DIR = LAB_DIR / "results"
MODEL_PATH = LAB_DIR / "lab3_model.pt"

CLASSES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]
IMG_SIZE = 160
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

EPOCHS = 8
TRAIN_BS = 32
EVAL_BS = 64
WEIGHT_DECAY = 1e-4
LR_HEAD = 3e-3
LR_BACKBONE = 3e-4

REGIMES = ["scratch", "frozen", "unfreeze"]
RUNS = [("scratch", 1), ("frozen", 1), ("frozen", 2), ("frozen", 3),
        ("unfreeze", 1), ("unfreeze", 2), ("unfreeze", 3)]

# Модулі верхнього рівня, які під час навчання тримаються в eval()
EVAL_MODULES = {
    "scratch": [],
    "frozen": ["conv1", "bn1", "layer1", "layer2", "layer3", "layer4"],
    "unfreeze": ["conv1", "bn1", "layer1", "layer2", "layer3"],
}
# Модулі верхнього рівня, параметри яких навчаються
TRAINABLE_MODULES = {
    "scratch": None,  # уся мережа
    "frozen": ["fc"],
    "unfreeze": ["layer4", "fc"],
}
TOP_MODULES = ["conv1", "bn1", "layer1", "layer2", "layer3", "layer4", "fc"]

# Контрольна таблиця поділу з умови: (кількість, сума числових імен)
CONTROL = {
    "buildings": {"train": (200, 1996761), "validation": (218, 4837323), "test": (219, 4837559)},
    "forest": {"train": (200, 2032625), "validation": (237, 5276962), "test": (237, 5291326)},
    "glacier": {"train": (200, 2183923), "validation": (276, 6135652), "test": (277, 6157250)},
    "mountain": {"train": (200, 1950345), "validation": (262, 5789535), "test": (263, 5849765)},
    "sea": {"train": (200, 1987613), "validation": (255, 5655068), "test": (255, 5668011)},
    "street": {"train": (200, 1841817), "validation": (250, 5541845), "test": (251, 5547533)},
    "Разом": {"train": (1200, 11993084), "validation": (1498, 33236385), "test": (1502, 33351444)},
}
PARTS = ["train", "validation", "test"]


# --------------------------------------------------------------------------- поділ
def class_dir(data_root: Path, part: str, label: str) -> Path:
    sub = "seg_train/seg_train" if part == "train" else "seg_test/seg_test"
    return Path(data_root) / sub / label


def build_split(data_root: Path) -> list[dict]:
    """Процедура поділу з умови. Повертає рядки (file, label, part)."""
    rows: list[dict] = []
    # train: один генератор для всіх класів по черзі
    rng = np.random.default_rng(0)
    for label in CLASSES:
        files = sorted(p.name for p in class_dir(data_root, "train", label).iterdir() if p.suffix == ".jpg")
        idx = np.arange(len(files))
        rng.shuffle(idx)
        for i in sorted(idx[:200].tolist(), key=lambda j: files[j]):
            rows.append({"file": files[i], "label": label, "part": "train"})
    # validation / test: новий генератор, один для всіх класів seg_test
    rng = np.random.default_rng(0)
    val_rows, test_rows = [], []
    for label in CLASSES:
        files = sorted(p.name for p in class_dir(data_root, "test", label).iterdir() if p.suffix == ".jpg")
        n_k = len(files)
        idx = np.arange(n_k)
        rng.shuffle(idx)
        cut = n_k // 2
        val_rows += [{"file": files[i], "label": label, "part": "validation"}
                     for i in sorted(idx[:cut].tolist(), key=lambda j: files[j])]
        test_rows += [{"file": files[i], "label": label, "part": "test"}
                      for i in sorted(idx[cut:].tolist(), key=lambda j: files[j])]
    return rows + val_rows + test_rows


def write_split(rows: list[dict], path: Path = SPLIT_CSV) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["file", "label", "part"], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def read_split(path: Path = SPLIT_CSV) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def split_table(rows: list[dict]) -> dict:
    """Кількість і сума числових імен для кожного класу й частини + рядок «Разом»."""
    tab = {c: {p: [0, 0] for p in PARTS} for c in CLASSES + ["Разом"]}
    for r in rows:
        num = int(Path(r["file"]).stem)
        for key in (r["label"], "Разом"):
            tab[key][r["part"]][0] += 1
            tab[key][r["part"]][1] += num
    return {c: {p: tuple(v) for p, v in d.items()} for c, d in tab.items()}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --------------------------------------------------------------------------- дані
def train_transform():
    return T.Compose([
        T.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0)),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])


def eval_transform():
    return T.Compose([
        T.Resize((IMG_SIZE, IMG_SIZE)),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])


class SplitDataset(Dataset):
    """Зображення однієї частини split.csv у порядку рядків файлу.

    Декодовані зображення кешуються в пам'яті (лише прискорення: випадкові
    перетворення застосовуються заново при кожному зверненні).
    """

    def __init__(self, data_root: Path, rows: list[dict], part: str, transform):
        self.items = [(class_dir(data_root, part, r["label"]) / r["file"], CLASSES.index(r["label"]), r["file"])
                      for r in rows if r["part"] == part]
        self.transform = transform
        self._cache: dict[int, Image.Image] = {}

    def __len__(self):
        return len(self.items)

    def image(self, i: int) -> Image.Image:
        if i not in self._cache:
            with Image.open(self.items[i][0]) as im:
                self._cache[i] = im.convert("RGB")
        return self._cache[i]

    def __getitem__(self, i):
        return self.transform(self.image(i)), self.items[i][1]

    @property
    def labels(self) -> np.ndarray:
        return np.array([it[1] for it in self.items])

    @property
    def files(self) -> list[str]:
        return [it[2] for it in self.items]


def train_loader(ds: Dataset) -> DataLoader:
    # без власного generator/sampler: перемішування бере глобальний генератор PyTorch
    return DataLoader(ds, batch_size=TRAIN_BS, shuffle=True, drop_last=False, num_workers=0)


def eval_loader(ds: Dataset) -> DataLoader:
    return DataLoader(ds, batch_size=EVAL_BS, shuffle=False, num_workers=0)


# --------------------------------------------------------------------------- модель і режими
def build_model(regime: str, seed: int):
    """Кроки 1–5 умови. Повертає (model, optimizer)."""
    assert regime in REGIMES
    # 1
    torch.manual_seed(seed)
    np.random.seed(seed)
    # 2
    weights = None if regime == "scratch" else torchvision.models.ResNet18_Weights.IMAGENET1K_V1
    model = torchvision.models.resnet18(weights=weights)
    # 3
    model.fc = nn.Linear(512, 6)
    # 4
    trainable = TRAINABLE_MODULES[regime]
    for name, p in model.named_parameters():
        p.requires_grad = trainable is None or name.split(".")[0] in trainable
    # 5
    model.to("cpu")
    if regime == "scratch":
        groups = [{"params": list(model.parameters()), "lr": LR_HEAD, "name": "all"}]
    elif regime == "frozen":
        groups = [{"params": list(model.fc.parameters()), "lr": LR_HEAD, "name": "fc"}]
    else:
        groups = [{"params": list(model.fc.parameters()), "lr": LR_HEAD, "name": "fc"},
                  {"params": list(model.layer4.parameters()), "lr": LR_BACKBONE, "name": "layer4"}]
    optimizer = torch.optim.AdamW(groups, lr=LR_HEAD, weight_decay=WEIGHT_DECAY)
    return model, optimizer


def set_train_mode(model: nn.Module, regime: str) -> None:
    """model.train(), потім eval() для модулів зі стовпця «У eval()»."""
    model.train()
    for name in EVAL_MODULES[regime]:
        getattr(model, name).eval()


# --------------------------------------------------------------------------- навчання
@torch.no_grad()
def predict_logits(model: nn.Module, loader: DataLoader) -> np.ndarray:
    model.eval()
    out = [model(x).float().cpu() for x, _ in loader]
    return torch.cat(out).numpy()


def macro_f1(labels: np.ndarray, logits: np.ndarray) -> float:
    return float(f1_score(labels, logits.argmax(1), average="macro", labels=list(range(6))))


def train_run(regime: str, seed: int, train_ds, val_ds, run_dir: Path, log=print) -> dict:
    """Один запуск протоколу з чекпоінтом після кожної епохи (точне відновлення RNG)."""
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = run_dir / "ckpt.pt"
    model, opt = build_model(regime, seed)
    crit = nn.CrossEntropyLoss()
    tl = train_loader(train_ds)
    vl = eval_loader(val_ds)
    y_val = val_ds.labels

    hist = {"train_loss": [], "val_macro_f1": [], "epoch_train_sec": [], "epoch_val_sec": []}
    start_epoch = 0
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        torch.set_rng_state(ck["torch_rng"])
        np.random.set_state(ck["np_rng"])
        hist = ck["hist"]
        start_epoch = ck["epoch"]
        log(f"  відновлено з чекпоінта після епохи {start_epoch}")

    for epoch in range(start_epoch, EPOCHS):
        t0 = time.perf_counter()
        set_train_mode(model, regime)
        total, n, steps = 0.0, 0, 0
        for x, y in tl:
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
            total += loss.item() * len(y)
            n += len(y)
            steps += 1
        assert n == len(train_ds) and steps == 38, (n, steps)
        t1 = time.perf_counter()
        logits = predict_logits(model, vl)
        f1 = macro_f1(y_val, logits)
        t2 = time.perf_counter()
        hist["train_loss"].append(total / n)
        hist["val_macro_f1"].append(f1)
        hist["epoch_train_sec"].append(t1 - t0)
        hist["epoch_val_sec"].append(t2 - t1)
        log(f"  {regime} seed{seed} епоха {epoch + 1}: loss {total / n:.4f}  val macro-F1 {f1:.4f}  "
            f"({t1 - t0:.0f} c навч. + {t2 - t1:.0f} c val)")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "torch_rng": torch.get_rng_state(),
                    "np_rng": np.random.get_state(), "hist": hist, "epoch": epoch + 1}, ckpt_path)
    return {"model": model, "val_logits": logits, "hist": hist}


# --------------------------------------------------------------------------- журнал
def git_info() -> dict:
    def run(*cmd):
        return subprocess.run(["git", *cmd], cwd=LAB_DIR, capture_output=True, text=True)
    head = run("rev-parse", "HEAD")
    commit = head.stdout.strip() if head.returncode == 0 else None
    st = run("status", "--porcelain", "--", ".")
    dirty = bool(st.stdout.strip()) if st.returncode == 0 else None
    return {"commit": commit, "uncommitted_changes": dirty}


def env_info() -> dict:
    return {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "numpy": np.__version__,
        "device": "cpu",
        "device_name": platform.processor() or platform.machine(),
        "torch_num_threads": torch.get_num_threads(),
        "platform": platform.platform(),
    }


def settings(regime: str, seed: int) -> dict:
    groups = {"scratch": [{"params": "all", "lr": LR_HEAD}],
              "frozen": [{"params": "fc", "lr": LR_HEAD}],
              "unfreeze": [{"params": "fc", "lr": LR_HEAD}, {"params": "layer4", "lr": LR_BACKBONE}]}[regime]
    return {
        "regime": regime,
        "seed": seed,
        "classes": CLASSES,
        "transforms": {
            "train": [
                {"RandomResizedCrop": {"size": IMG_SIZE, "scale": [0.7, 1.0], "ratio": [3 / 4, 4 / 3],
                                       "interpolation": "bilinear", "antialias": True}},
                {"RandomHorizontalFlip": {"p": 0.5}},
                "ToTensor",
                {"Normalize": {"mean": MEAN, "std": STD}},
            ],
            "validation_test": [
                {"Resize": {"size": [IMG_SIZE, IMG_SIZE], "interpolation": "bilinear", "antialias": True}},
                "ToTensor",
                {"Normalize": {"mean": MEAN, "std": STD}},
            ],
            "image_open": "PIL.Image.open(...).convert('RGB')",
        },
        "model": {
            "arch": "torchvision.models.resnet18",
            "weights": None if regime == "scratch" else "ResNet18_Weights.IMAGENET1K_V1",
            "fc": "torch.nn.Linear(512, 6), standard init",
            "trainable_modules": TRAINABLE_MODULES[regime] or "all",
            "eval_modules_during_training": EVAL_MODULES[regime],
            "batchnorm": {"momentum": 0.1, "eps": 1e-5},
            "seeding": "torch.manual_seed(seed); np.random.seed(seed) before model construction",
        },
        "optimizer": {
            "name": "torch.optim.AdamW",
            "param_groups": groups,
            "weight_decay": WEIGHT_DECAY,
            "betas": [0.9, 0.999], "eps": 1e-8, "amsgrad": False,
            "lr_schedule": None, "grad_clipping": None,
        },
        "loss": {"name": "CrossEntropyLoss", "reduction": "mean", "label_smoothing": 0.0, "weight": None},
        "loop": {
            "epochs": EPOCHS, "steps_per_epoch": 38, "total_steps": 304,
            "train_loader": {"batch_size": TRAIN_BS, "shuffle": True, "drop_last": False, "num_workers": 0,
                             "generator": None, "sampler": None},
            "eval_loader": {"batch_size": EVAL_BS, "shuffle": False, "num_workers": 0},
            "precision": "float32", "mixed_precision": False,
            "early_stopping": False, "checkpoint_selection": "none, weights after epoch 8",
            "epoch_loss": "sum_b L_b*|b| / 1200 (loss before optimizer step)",
            "val_metric": "sklearn f1_score(average='macro') after every epoch",
        },
    }
