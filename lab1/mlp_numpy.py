"""NumPy-мережа X -> Linear(4, 8) -> ReLU -> Linear(8, 3) з ручним backprop (float64).

Ваги зберігаються у формі (in, out): Z = A @ W + b, рядки - об'єкти пакета.
Автоматичного диференціювання тут немає.
"""
import numpy as np

D_IN, D_HID, D_OUT = 4, 8, 3


def init_params(seed: int = 0) -> dict:
    """He для W1, Xavier для W2, нульові зсуви. Новий rng: спершу W1, потім W2."""
    rng = np.random.default_rng(seed)
    W1 = rng.normal(0.0, np.sqrt(2.0 / D_IN), size=(D_IN, D_HID))
    W2 = rng.normal(0.0, np.sqrt(2.0 / (D_HID + D_OUT)), size=(D_HID, D_OUT))
    return {"W1": W1, "b1": np.zeros(D_HID), "W2": W2, "b2": np.zeros(D_OUT)}


def log_softmax(Z: np.ndarray) -> np.ndarray:
    """Стабільний log-softmax по рядках: зсув на максимум рядка, потім log-sum-exp."""
    m = Z.max(axis=1, keepdims=True)
    S = Z - m                      # усі елементи <= 0, найбільший = 0 -> exp не переповнюється
    return S - np.log(np.exp(S).sum(axis=1, keepdims=True))   # сума >= 1 -> log не дає -inf


def cross_entropy(logits: np.ndarray, y: np.ndarray):
    """Середня за об'єктами крос-ентропія; повертає (L, log_probs)."""
    logp = log_softmax(logits)
    n = logits.shape[0]
    loss = -logp[np.arange(n), y].mean()
    return float(loss), logp


def forward(params: dict, X: np.ndarray, y: np.ndarray):
    """Прямий прохід. Повертає (loss, cache) з усім, що потрібно для backward."""
    Z1 = X @ params["W1"] + params["b1"]        # (N, 8) передактивації
    A1 = np.maximum(Z1, 0.0)                    # (N, 8) активації ReLU
    Z2 = A1 @ params["W2"] + params["b2"]       # (N, 3) логіти
    loss, logp = cross_entropy(Z2, y)
    cache = {"X": X, "y": y, "Z1": Z1, "A1": A1, "logp": logp}
    return loss, cache


def loss_only(params: dict, X: np.ndarray, y: np.ndarray) -> float:
    return forward(params, X, y)[0]


def backward(params: dict, cache: dict, buggy: bool = False) -> dict:
    """Ручний зворотний прохід (лекція 3, пакетна форма).

    buggy=True відтворює дослід п. 4: градієнт за логітами НЕ ділиться на N
    (функція втрат при цьому не змінюється). За замовчуванням - правильна версія.
    """
    X, y, Z1, A1, logp = cache["X"], cache["y"], cache["Z1"], cache["A1"], cache["logp"]
    n = X.shape[0]

    P = np.exp(logp)                            # softmax-імовірності, (N, 3)
    Y = np.zeros_like(P)
    Y[np.arange(n), y] = 1.0                    # one-hot, (N, 3)
    dZ2 = P - Y                                 # (N, 3)
    if not buggy:
        dZ2 = dZ2 / n                           # 1/N від усереднення втрати - один раз, на виході

    dW2 = A1.T @ dZ2                            # (8, N)(N, 3) = (8, 3)
    db2 = dZ2.sum(axis=0)                       # (3,)
    dA1 = dZ2 @ params["W2"].T                  # (N, 3)(3, 8) = (N, 8)
    dZ1 = dA1 * (Z1 > 0)                        # маска ReLU, у нулі похідна 0 (як у PyTorch); (N, 8)
    dW1 = X.T @ dZ1                             # (4, N)(N, 8) = (4, 8)
    db1 = dZ1.sum(axis=0)                       # (8,)
    return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}


def predict(params: dict, X: np.ndarray) -> np.ndarray:
    A1 = np.maximum(X @ params["W1"] + params["b1"], 0.0)
    return (A1 @ params["W2"] + params["b2"]).argmax(axis=1)
