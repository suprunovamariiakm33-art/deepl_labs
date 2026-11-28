"""Еталонна реалізація в PyTorch (лише для звірки, autograd)."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def build_torch_model(params: dict) -> nn.Sequential:
    """Еквівалентна мережа float64 з параметрами, скопійованими з NumPy.

    nn.Linear зберігає weight як (out, in), тому W1, W2 транспонуються.
    """
    model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 3)).double()
    with torch.no_grad():
        model[0].weight.copy_(torch.from_numpy(params["W1"].T.copy()))
        model[0].bias.copy_(torch.from_numpy(params["b1"].copy()))
        model[2].weight.copy_(torch.from_numpy(params["W2"].T.copy()))
        model[2].bias.copy_(torch.from_numpy(params["b2"].copy()))
    return model


def torch_loss_and_grads(params: dict, X: np.ndarray, y: np.ndarray):
    """Втрата й градієнти autograd, переведені в NumPy-форму (in, out)."""
    model = build_torch_model(params)
    model.zero_grad()
    logits = model(torch.from_numpy(X))
    loss = F.cross_entropy(logits, torch.from_numpy(y), reduction="mean")
    loss.backward()
    grads = {
        "W1": model[0].weight.grad.numpy().T.copy(),
        "b1": model[0].bias.grad.numpy().copy(),
        "W2": model[2].weight.grad.numpy().T.copy(),
        "b2": model[2].bias.grad.numpy().copy(),
    }
    return float(loss.item()), grads
