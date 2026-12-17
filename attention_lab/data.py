"""The needle-retrieval task: a minimal problem only attention solves well.

Each sequence has ``T - 1`` memory slots followed by one query slot.
Every memory slot stores a distinct key (one-hot) and a scalar value.
The query slot repeats one of the keys and asks: *what value was stored
under this key?*  Answering requires content-based lookup — the model
must compare the query against every slot and copy the matching value —
which is exactly what self-attention computes.

Encoding (``d_model = n_keys + 3``)::

    dims [0:n_keys]   one-hot key
    dim  n_keys       stored value (0 at the query slot)
    dim  n_keys + 1   is_query flag (1 only at the last slot)
    dim  n_keys + 2   constant 1 (lets projections learn offsets)
"""

from __future__ import annotations

import numpy as np


def make_retrieval_dataset(
    n_samples: int,
    n_keys: int = 5,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Generate ``n_samples`` retrieval sequences.

    Returns ``(X, y, meta)`` where ``X`` has shape
    ``(n_samples, n_keys + 1, n_keys + 3)``, ``y`` is the value stored
    under the queried key, and ``meta`` records the queried key and the
    slot it lives in (for visualisation and sanity checks).
    """
    rng = np.random.default_rng(seed)
    seq_len = n_keys + 1
    d_model = n_keys + 3
    X = np.zeros((n_samples, seq_len, d_model))
    y = np.zeros(n_samples)
    query_key = np.zeros(n_samples, dtype=int)
    match_slot = np.zeros(n_samples, dtype=int)

    for i in range(n_samples):
        keys = rng.permutation(n_keys)          # each key used once
        values = rng.uniform(-1.0, 1.0, size=n_keys)
        slot = int(rng.integers(0, n_keys))     # slot the query asks about
        for t in range(n_keys):
            X[i, t, keys[t]] = 1.0              # one-hot key
            X[i, t, n_keys] = values[t]         # stored value
            X[i, t, n_keys + 2] = 1.0           # constant
        q = seq_len - 1
        X[i, q, keys[slot]] = 1.0               # query repeats the key
        X[i, q, n_keys + 1] = 1.0               # is_query flag
        X[i, q, n_keys + 2] = 1.0
        y[i] = values[slot]
        query_key[i] = keys[slot]
        match_slot[i] = slot

    meta = {"query_key": query_key, "match_slot": match_slot, "n_keys": n_keys}
    return X, y, meta
