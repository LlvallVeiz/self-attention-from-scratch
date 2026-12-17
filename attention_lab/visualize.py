"""ASCII rendering of attention weights — no plotting dependency needed."""

from __future__ import annotations

import numpy as np

_BLOCKS = " .:-=+*#%@"


def heatmap(weights: np.ndarray, row_labels: list[str] | None = None,
            col_labels: list[str] | None = None) -> str:
    """Render a 2-D weight matrix as text: one row per query position.

    Each cell shows a density character plus the numeric weight, so the
    picture stays honest — you can read the exact numbers off it.
    """
    weights = np.asarray(weights, dtype=float)
    if weights.ndim != 2:
        raise ValueError("weights must be 2-D")
    rows, cols = weights.shape
    row_labels = row_labels or [f"q{i}" for i in range(rows)]
    col_labels = col_labels or [f"k{j}" for j in range(cols)]
    label_w = max(len(s) for s in row_labels)
    header = " " * (label_w + 1) + " ".join(f"{c:>6}" for c in col_labels)
    lines = [header]
    for i in range(rows):
        cells = []
        for j in range(cols):
            w = weights[i, j]
            ch = _BLOCKS[min(len(_BLOCKS) - 1, int(w * len(_BLOCKS)))]
            cells.append(f"{ch}{w:5.2f}")
        lines.append(f"{row_labels[i]:>{label_w}} " + " ".join(cells))
    return "\n".join(lines)
