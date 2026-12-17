"""Self-attention from scratch: scaled dot-product attention, Q/K/V
projections, causal and padding masks, a hand-derived backward pass,
and a needle-retrieval task that only content-based lookup can solve.
numpy is the only dependency.
"""

from .core import (
    causal_mask,
    combine_masks,
    masked_softmax,
    padding_mask,
    scaled_dot_product_attention,
    softmax,
)
from .data import make_retrieval_dataset
from .gradcheck import gradient_check
from .layer import SelfAttention
from .training import RetrievalModel, train_retrieval
from .visualize import heatmap

__all__ = [
    "SelfAttention",
    "RetrievalModel",
    "causal_mask",
    "combine_masks",
    "gradient_check",
    "heatmap",
    "make_retrieval_dataset",
    "masked_softmax",
    "padding_mask",
    "scaled_dot_product_attention",
    "softmax",
    "train_retrieval",
]
