"""Finite-difference gradient checking for the hand-derived backward.

The scalar probe loss is ``L = sum(forward(X, mask) * G)`` for a fixed
random ``G``; then ``dL/dout = G`` exactly, so one backward call gives
every analytic gradient.  Each parameter (and each input entry) is then
perturbed by ``+/- eps`` and the central difference
``(L(+eps) - L(-eps)) / (2 eps)`` is compared against it.
"""

from __future__ import annotations

import numpy as np

from .layer import SelfAttention


def gradient_check(
    layer: SelfAttention,
    X: np.ndarray,
    mask: np.ndarray | None = None,
    eps: float = 1e-6,
    seed: int = 123,
) -> dict:
    """Compare analytic vs numerical gradients for all params and X.

    Returns a dict with the maximum absolute error overall and per
    tensor, plus how many scalar entries were checked.  With float64
    and ``eps=1e-6`` a correct backward lands around 1e-9..1e-10.
    """
    rng = np.random.default_rng(seed)
    out, _ = layer.forward(X, mask)
    G = rng.normal(size=out.shape)

    def loss() -> float:
        o, _ = layer.forward(X, mask)
        return float(np.sum(o * G))

    layer.forward(X, mask)
    d_X = layer.backward(G)
    analytic = {name: g.copy() for name, g in layer.grads.items()}
    analytic["X"] = d_X.copy()

    errors: dict[str, float] = {}
    checked = 0

    def check_tensor(name: str, arr: np.ndarray) -> None:
        nonlocal checked
        max_err = 0.0
        it = np.nditer(arr, flags=["multi_index"])
        while not it.finished:
            idx = it.multi_index
            original = arr[idx]
            arr[idx] = original + eps
            loss_plus = loss()
            arr[idx] = original - eps
            loss_minus = loss()
            arr[idx] = original
            numeric = (loss_plus - loss_minus) / (2.0 * eps)
            max_err = max(max_err, abs(numeric - analytic[name][idx]))
            checked += 1
            it.iternext()
        errors[name] = max_err

    for name, param in layer.params.items():
        check_tensor(name, param)
    check_tensor("X", X)

    # Leave the layer in a consistent state for the caller.
    layer.forward(X, mask)
    return {
        "max_abs_err": max(errors.values()),
        "per_tensor": errors,
        "checked": checked,
        "eps": eps,
    }
