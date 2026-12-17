"""A multi-head self-attention layer with a hand-derived backward pass.

Forward (per head h, following Vaswani et al., 2017)::

    Q = X Wq + bq      K = X Wk + bk      V = X Wv + bv
    head_h = softmax(Q_h K_h^T / sqrt(d_k) + mask) V_h
    out = concat(head_1, ..., head_H) Wo + bo

Backward is derived by hand (no autograd anywhere):

- output projection: standard linear-layer gradients;
- ``dA = dContext V^T`` and ``dV = A^T dContext`` for ``context = A V``;
- softmax Jacobian: ``dS = A * (dA - sum(dA * A))`` row-wise.  Masked
  positions have ``A = 0`` so their score gradient is automatically 0;
- ``dQ = dS K`` and ``dK = dS^T Q`` for ``S = Q K^T / sqrt(d_k)``;
- input gradient sums the three projection paths.

Correctness is not asserted, it is checked: ``attention_lab.gradcheck``
compares every analytic gradient against central finite differences.
"""

from __future__ import annotations

import numpy as np

from .core import masked_softmax


class SelfAttention:
    """Multi-head self-attention over batches of shape (B, T, d_model)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 1,
        rng: np.random.Generator | None = None,
        init_scale: float | None = None,
    ) -> None:
        if d_model % n_heads != 0:
            raise ValueError(
                f"d_model={d_model} must be divisible by n_heads={n_heads}"
            )
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        rng = rng if rng is not None else np.random.default_rng(0)
        # Xavier/Glorot scale keeps projection outputs at unit-ish variance.
        scale = init_scale if init_scale is not None else np.sqrt(1.0 / d_model)
        self.params: dict[str, np.ndarray] = {
            "Wq": rng.normal(0.0, scale, (d_model, d_model)),
            "bq": np.zeros(d_model),
            "Wk": rng.normal(0.0, scale, (d_model, d_model)),
            "bk": np.zeros(d_model),
            "Wv": rng.normal(0.0, scale, (d_model, d_model)),
            "bv": np.zeros(d_model),
            "Wo": rng.normal(0.0, scale, (d_model, d_model)),
            "bo": np.zeros(d_model),
        }
        self.grads: dict[str, np.ndarray] = {
            name: np.zeros_like(p) for name, p in self.params.items()
        }
        self._cache: dict | None = None

    # -- shape helpers -------------------------------------------------
    def _split_heads(self, x: np.ndarray) -> np.ndarray:
        """(B, T, d_model) -> (B, H, T, d_k)."""
        B, T, _ = x.shape
        return x.reshape(B, T, self.n_heads, self.d_k).transpose(0, 2, 1, 3)

    def _merge_heads(self, x: np.ndarray) -> np.ndarray:
        """(B, H, T, d_k) -> (B, T, d_model)."""
        B, _, T, _ = x.shape
        return x.transpose(0, 2, 1, 3).reshape(B, T, self.d_model)

    # -- forward / backward --------------------------------------------
    def forward(
        self, X: np.ndarray, mask: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run attention.  Returns ``(output, weights)``.

        ``X`` has shape (B, T, d_model); ``mask`` is a boolean
        allowed-mask broadcastable to (B, H, T, T) (see
        ``attention_lab.core``).  ``weights`` has shape (B, H, T, T).
        """
        X = np.asarray(X, dtype=float)
        if X.ndim != 3 or X.shape[-1] != self.d_model:
            raise ValueError(
                f"expected X of shape (B, T, {self.d_model}), got {X.shape}"
            )
        p = self.params
        Q = self._split_heads(X @ p["Wq"] + p["bq"])
        K = self._split_heads(X @ p["Wk"] + p["bk"])
        V = self._split_heads(X @ p["Wv"] + p["bv"])
        scores = np.matmul(Q, K.transpose(0, 1, 3, 2)) / np.sqrt(self.d_k)
        weights = masked_softmax(scores, mask)
        context = self._merge_heads(np.matmul(weights, V))
        out = context @ p["Wo"] + p["bo"]
        self._cache = {
            "X": X, "Q": Q, "K": K, "V": V,
            "weights": weights, "context": context,
        }
        return out, weights

    def backward(self, d_out: np.ndarray) -> np.ndarray:
        """Backpropagate ``d_out`` (same shape as the forward output).

        Fills ``self.grads`` for every parameter and returns ``dX``.
        Must be called after :meth:`forward`.
        """
        if self._cache is None:
            raise RuntimeError("call forward() before backward()")
        c = self._cache
        X, Q, K, V = c["X"], c["Q"], c["K"], c["V"]
        A, context = c["weights"], c["context"]
        p = self.params
        d_out = np.asarray(d_out, dtype=float)

        # Output projection: out = context @ Wo + bo
        self.grads["Wo"] = np.einsum("btd,bte->de", context, d_out)
        self.grads["bo"] = d_out.sum(axis=(0, 1))
        d_context = self._split_heads(d_out @ p["Wo"].T)

        # context_h = A_h @ V_h
        d_A = np.matmul(d_context, V.transpose(0, 1, 3, 2))
        d_V = np.matmul(A.transpose(0, 1, 3, 2), d_context)

        # Softmax Jacobian (row-wise): dS = A * (dA - <dA, A>)
        d_scores = A * (d_A - np.sum(d_A * A, axis=-1, keepdims=True))
        d_scores = d_scores / np.sqrt(self.d_k)

        # scores = Q K^T / sqrt(d_k)
        d_Q = np.matmul(d_scores, K)
        d_K = np.matmul(d_scores.transpose(0, 1, 3, 2), Q)

        d_q = self._merge_heads(d_Q)
        d_k = self._merge_heads(d_K)
        d_v = self._merge_heads(d_V)

        # Q/K/V projections: each is a linear layer on X.
        for name, d_proj in (("q", d_q), ("k", d_k), ("v", d_v)):
            self.grads[f"W{name}"] = np.einsum("btd,bte->de", X, d_proj)
            self.grads[f"b{name}"] = d_proj.sum(axis=(0, 1))

        d_X = d_q @ p["Wq"].T + d_k @ p["Wk"].T + d_v @ p["Wv"].T
        return d_X

    def num_parameters(self) -> int:
        return int(sum(p.size for p in self.params.values()))
