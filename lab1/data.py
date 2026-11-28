"""Iris: стратифікований поділ 70/30 і стандартизація за статистиками train."""
import numpy as np
from sklearn.datasets import load_iris

N_TRAIN_PER_CLASS = 35


def load_split(seed: int = 0):
    """Повертає (X_train, y_train, X_test, y_test, stats) у float64.

    Порядок дій точно за умовою: rng = default_rng(seed); класи 0, 1, 2 по черзі;
    перемішати індекси класу (rng.permutation); перші 35 -> train, решта 15 -> test.
    """
    iris = load_iris()
    X = iris.data.astype(np.float64)
    y = iris.target.astype(np.int64)

    rng = np.random.default_rng(seed)
    train_idx, test_idx = [], []
    for c in (0, 1, 2):
        idx = rng.permutation(np.flatnonzero(y == c))
        train_idx.append(idx[:N_TRAIN_PER_CLASS])
        test_idx.append(idx[N_TRAIN_PER_CLASS:])
    train_idx = np.concatenate(train_idx)
    test_idx = np.concatenate(test_idx)

    X_train, y_train = X[train_idx], y[train_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    # Статистики лише з train, std з ddof=0; ті самі - для test.
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0, ddof=0)
    X_train = (X_train - mean) / std
    X_test = (X_test - mean) / std
    stats = {"mean": mean, "std": std, "train_idx": train_idx, "test_idx": test_idx}
    return X_train, y_train, X_test, y_test, stats
