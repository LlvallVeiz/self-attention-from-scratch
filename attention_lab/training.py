"""Train the attention layer on needle retrieval with hand-written Adam.

Model: one :class:`~attention_lab.layer.SelfAttention` layer under a
causal mask, then a scalar linear readout on the query slot's output.
Only the attention projections and the readout are learned; the input
encoding is fixed (see ``attention_lab.data``).  Every gradient comes
from the manual backward pass — training doubles as an end-to-end test
of it.
"""

from __future__ import annotations

import numpy as np

from .core import causal_mask
from .data import make_retrieval_dataset
from .layer import SelfAttention


class Adam:
    """Minimal Adam optimiser (Kingma & Ba, 2014) over named arrays."""

    def __init__(self, params: dict[str, np.ndarray], lr: float = 0.01,
                 beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        self.params = params
        self.lr, self.beta1, self.beta2, self.eps = lr, beta1, beta2, eps
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, grads: dict[str, np.ndarray]) -> None:
        self.t += 1
        for name, p in self.params.items():
            g = grads[name]
            self.m[name] = self.beta1 * self.m[name] + (1 - self.beta1) * g
            self.v[name] = self.beta2 * self.v[name] + (1 - self.beta2) * g * g
            m_hat = self.m[name] / (1 - self.beta1 ** self.t)
            v_hat = self.v[name] / (1 - self.beta2 ** self.t)
            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


class RetrievalModel:
    """Self-attention + scalar readout on the final (query) position."""

    def __init__(self, d_model: int, n_heads: int = 1, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.attention = SelfAttention(d_model, n_heads=n_heads, rng=rng)
        self.params: dict[str, np.ndarray] = dict(self.attention.params)
        self.params["w_read"] = rng.normal(0.0, np.sqrt(1.0 / d_model), d_model)
        self.params["b_read"] = np.zeros(1)
        # Share arrays so Adam updates the layer in place.
        self.attention.params = {k: self.params[k] for k in self.attention.params}

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mask = causal_mask(X.shape[1])
        out, weights = self.attention.forward(X, mask)
        pred = out[:, -1, :] @ self.params["w_read"] + self.params["b_read"][0]
        return pred, weights

    def loss_and_grads(self, X: np.ndarray, y: np.ndarray) -> tuple[float, dict]:
        mask = causal_mask(X.shape[1])
        out, _ = self.attention.forward(X, mask)
        last = out[:, -1, :]
        pred = last @ self.params["w_read"] + self.params["b_read"][0]
        err = pred - y
        loss = float(np.mean(err ** 2))
        d_pred = 2.0 * err / len(y)
        grads: dict[str, np.ndarray] = {
            "w_read": last.T @ d_pred,
            "b_read": np.array([d_pred.sum()]),
        }
        d_out = np.zeros_like(out)
        d_out[:, -1, :] = np.outer(d_pred, self.params["w_read"])
        self.attention.backward(d_out)
        grads.update(self.attention.grads)
        return loss, grads


def train_retrieval(
    epochs: int = 400,
    n_train: int = 512,
    n_test: int = 512,
    n_keys: int = 5,
    n_heads: int = 1,
    lr: float = 0.01,
    seed: int = 0,
    log_every: int = 50,
) -> dict:
    """Train on retrieval and report train/test MSE plus attention focus.

    A single head is used by default so the learned weights stay
    directly interpretable (the layer itself supports many heads).
    ``focus`` is the mean attention weight (averaged over heads) that
    the query slot puts on the slot actually holding the queried key —
    a direct, interpretable measure that the model learned to look at
    the right place.  Chance level is ``1 / (n_keys + 1)``.
    """
    X_train, y_train, _ = make_retrieval_dataset(n_train, n_keys, seed=seed)
    X_test, y_test, meta_test = make_retrieval_dataset(
        n_test, n_keys, seed=seed + 1000
    )
    d_model = n_keys + 3
    model = RetrievalModel(d_model, n_heads=n_heads, seed=seed)
    opt = Adam(model.params, lr=lr)

    history: list[tuple[int, float]] = []
    for epoch in range(1, epochs + 1):
        loss, grads = model.loss_and_grads(X_train, y_train)
        opt.step(grads)
        if epoch == 1 or epoch % log_every == 0 or epoch == epochs:
            history.append((epoch, loss))

    train_pred, _ = model.predict(X_train)
    test_pred, weights = model.predict(X_test)
    # weights: (B, H, T, T); query row is T-1, matched slot per sample.
    q_weights = weights.mean(axis=1)[:, -1, :]          # (B, T)
    focus = float(np.mean(q_weights[np.arange(n_test), meta_test["match_slot"]]))
    argmax_hit = float(np.mean(
        np.argmax(q_weights, axis=1) == meta_test["match_slot"]
    ))
    return {
        "model": model,
        "history": history,
        "train_mse": float(np.mean((train_pred - y_train) ** 2)),
        "test_mse": float(np.mean((test_pred - y_test) ** 2)),
        "baseline_mse": float(np.mean(y_test ** 2)),  # predicting 0
        "focus": focus,
        "argmax_hit": argmax_hit,
        "chance_focus": 1.0 / (n_keys + 1),
        "n_params": int(sum(p.size for p in model.params.values())),
        "X_test": X_test, "y_test": y_test, "meta_test": meta_test,
    }
