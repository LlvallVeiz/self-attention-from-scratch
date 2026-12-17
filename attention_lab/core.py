"""Core attention primitives, implemented from scratch with numpy only.

The central operation is scaled dot-product attention (Vaswani et al.,
2017):

    Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V

Masks in this module are boolean *allowed* masks: ``True`` means the
query position may attend to that key position, ``False`` means it may
not.  Masked positions receive exactly zero attention weight.
"""

from __future__ import annotations

import numpy as np


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax.

    Subtracting the row maximum before exponentiating keeps ``exp`` away
    from overflow for large logits without changing the result, because
    softmax is invariant to adding a constant to every logit in a row.
    """
    x = np.asarray(x, dtype=float)
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=axis, keepdims=True)


def masked_softmax(scores: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Softmax over the last axis with an optional boolean allowed-mask.

    ``mask`` must broadcast against ``scores``.  Disallowed positions get
    weight exactly 0.  A row in which *every* position is disallowed gets
    an all-zero weight row (instead of NaNs), which is the convention the
    layer's backward pass relies on.
    """
    scores = np.asarray(scores, dtype=float)
    if mask is None:
        return softmax(scores, axis=-1)
    mask = np.broadcast_to(np.asarray(mask, dtype=bool), scores.shape)
    # Row max over allowed positions only; rows with none allowed use 0.
    neg_inf = np.where(mask, scores, -np.inf)
    row_max = np.max(neg_inf, axis=-1, keepdims=True)
    row_max = np.where(np.isfinite(row_max), row_max, 0.0)
    exp = np.where(mask, np.exp(scores - row_max), 0.0)
    denom = np.sum(exp, axis=-1, keepdims=True)
    return np.divide(exp, denom, out=np.zeros_like(exp), where=denom > 0)


def scaled_dot_product_attention(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Scaled dot-product attention.

    Parameters
    ----------
    Q : (..., T_q, d_k) queries
    K : (..., T_k, d_k) keys
    V : (..., T_k, d_v) values
    mask : boolean allowed-mask broadcastable to (..., T_q, T_k), optional

    Returns
    -------
    output : (..., T_q, d_v) weighted sum of values
    weights : (..., T_q, T_k) attention weights (rows sum to 1, or to 0
        for fully masked rows)

    The ``1 / sqrt(d_k)`` scale keeps the variance of the dot products
    roughly independent of ``d_k``; without it, large dot products push
    the softmax into regions with vanishing gradients.
    """
    Q = np.asarray(Q, dtype=float)
    K = np.asarray(K, dtype=float)
    V = np.asarray(V, dtype=float)
    if Q.shape[-1] != K.shape[-1]:
        raise ValueError(f"Q/K head dim mismatch: {Q.shape[-1]} vs {K.shape[-1]}")
    if K.shape[-2] != V.shape[-2]:
        raise ValueError(f"K/V sequence mismatch: {K.shape[-2]} vs {V.shape[-2]}")
    d_k = Q.shape[-1]
    scores = np.matmul(Q, np.swapaxes(K, -1, -2)) / np.sqrt(d_k)
    weights = masked_softmax(scores, mask)
    return np.matmul(weights, V), weights


def causal_mask(seq_len: int) -> np.ndarray:
    """(T, T) allowed-mask where position i may attend to positions <= i.

    This is the autoregressive (decoder) mask: no position can see the
    future, so the model cannot cheat by reading the token it must
    predict.
    """
    if seq_len <= 0:
        raise ValueError("seq_len must be positive")
    return np.tril(np.ones((seq_len, seq_len), dtype=bool))


def padding_mask(lengths: np.ndarray, max_len: int | None = None) -> np.ndarray:
    """Allowed-mask for padded batches.

    ``lengths`` holds the true length of each sequence in a batch of
    shape (B,).  Returns a boolean array of shape (B, 1, 1, max_len)
    that broadcasts over heads and query positions: ``True`` for real
    key positions, ``False`` for padding.
    """
    lengths = np.asarray(lengths, dtype=int)
    if lengths.ndim != 1:
        raise ValueError("lengths must be 1-D")
    if max_len is None:
        max_len = int(lengths.max()) if lengths.size else 0
    positions = np.arange(max_len)[None, :]
    return (positions < lengths[:, None])[:, None, None, :]


def combine_masks(*masks: np.ndarray | None) -> np.ndarray | None:
    """Logical AND of several allowed-masks (``None`` entries ignored).

    Returns ``None`` when every input is ``None``.  The result is the
    broadcast shape of the inputs, e.g. combining a (T, T) causal mask
    with a (B, 1, 1, T) padding mask gives (B, 1, T, T).
    """
    present = [np.asarray(m, dtype=bool) for m in masks if m is not None]
    if not present:
        return None
    result = present[0]
    for m in present[1:]:
        result = np.logical_and(result, m)
    return result
