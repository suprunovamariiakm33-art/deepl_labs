"""Перевірки: звірка з PyTorch і центральні різниці."""
import numpy as np

from mlp_numpy import backward, forward, loss_only
from reference_torch import torch_loss_and_grads

TOL_TORCH = 1e-12
TOL_NUM = 1e-7
EPS = 1e-6
NUM_PARAMS = [("W1", (0, 0)), ("b1", (0,)), ("W2", (0, 0)), ("b2", (0,))]
NAMES = ["W1", "b1", "W2", "b2"]


def compare_with_torch(params, X, y, buggy=False):
    """Пункт 2: втрата й усі елементи чотирьох градієнтів, критерій |a-b| <= 1e-12."""
    loss_np, cache = forward(params, X, y)
    grads_np = backward(params, cache, buggy=buggy)
    loss_t, grads_t = torch_loss_and_grads(params, X, y)

    rows = []
    d = abs(loss_np - loss_t)
    fin = bool(np.isfinite(loss_np) and np.isfinite(loss_t))
    rows.append({"name": "loss", "max_abs_diff": float(d), "passed": bool(fin and d <= TOL_TORCH)})
    for k in NAMES:
        a, b = grads_np[k], grads_t[k]
        assert a.shape == b.shape, (k, a.shape, b.shape)
        fin = bool(np.isfinite(a).all() and np.isfinite(b).all())
        dmax = float(np.max(np.abs(a - b)))
        rows.append({"name": k, "max_abs_diff": dmax, "passed": bool(fin and dmax <= TOL_TORCH)})
    return {"loss_numpy": loss_np, "loss_torch": loss_t, "rows": rows,
            "grads_numpy": grads_np, "grads_torch": grads_t}


def numeric_derivative(params, X, y, name, idx, eps=EPS):
    """g_num = (L+ - L-) / (2 eps); параметр після обчислення відновлюється."""
    theta = params[name]
    orig = theta[idx]
    theta[idx] = orig + eps
    L_plus = loss_only(params, X, y)
    theta[idx] = orig - eps
    L_minus = loss_only(params, X, y)
    theta[idx] = orig
    return (L_plus - L_minus) / (2.0 * eps)


def relu_masks_stable(params, X, name, idx, eps=EPS):
    """Чи не перетинає збурення +-eps злам ReLU: маски 1[Z1>0] при theta-eps, theta, theta+eps однакові."""
    def mask():
        return (X @ params["W1"] + params["b1"]) > 0
    theta = params[name]
    orig = theta[idx]
    m0 = mask()
    theta[idx] = orig + eps
    mp = mask()
    theta[idx] = orig - eps
    mm = mask()
    theta[idx] = orig
    return bool((m0 == mp).all() and (m0 == mm).all())


def numeric_check(params, X, y, buggy=False, eps=EPS):
    """Пункт 3: чотири параметри, критерій |g_num - g_manual| <= 1e-7."""
    _, cache = forward(params, X, y)
    grads = backward(params, cache, buggy=buggy)
    rows = []
    for name, idx in NUM_PARAMS:
        g_man = float(grads[name][idx])
        g_num = float(numeric_derivative(params, X, y, name, idx, eps))
        diff = abs(g_num - g_man)
        rows.append({
            "param": f"{name}[{', '.join(map(str, idx))}]",
            "grad_backward": g_man,
            "grad_numeric": g_num,
            "abs_diff": diff,
            "passed": bool(np.isfinite(g_man) and np.isfinite(g_num) and diff <= TOL_NUM),
            "relu_masks_stable": relu_masks_stable(params, X, name, idx, eps),
        })
    return rows

