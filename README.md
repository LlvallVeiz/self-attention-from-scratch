# Self-Attention from Scratch

The mechanism at the heart of the Transformer — **scaled dot-product
attention** with learned query/key/value projections, multi-head
splitting, causal and padding masks, and a **hand-derived backward
pass** — implemented from first principles in pure numpy. No PyTorch,
no TensorFlow, no autograd: every gradient is derived in the code and
then *proven* against finite differences.

Built by [Muhammad Rivaldy Pratama](https://github.com/LlvallVeiz) (LlvallVeiz).

Two demonstrations:

- **Gradient check** — the manual backward pass for a 2-head layer
  under a combined causal + padding mask agrees with central finite
  differences on all 368 scalar gradients (max error ~1.7e-9).
- **Needle retrieval** — sequences store values under keys; a query
  slot repeats one key and the model must copy the matching value.
  Answering requires content-based lookup, which is exactly what
  attention computes. A single attention layer (297 parameters)
  learns it: test MSE 0.00034 vs 0.339 for predicting zero, and the
  query's largest attention weight lands on the correct slot in
  100% of 512 held-out sequences.

## Headline results (real run, see `examples/output.txt`)

```text
== gradient check (manual backward vs central finite differences) ==
  layer: d_model=8, heads=2, batch=2, seq=5, causal+padding mask
  checked 368 scalar gradients, eps=1e-06
    dL/dWq   max_abs_err=1.529e-09
    ...
    dL/dX    max_abs_err=1.673e-09
  overall max_abs_err=1.673e-09

== needle retrieval: learn to copy the value stored under a key ==
  epoch    1  train MSE=0.576111
  epoch  100  train MSE=0.013880
  epoch  400  train MSE=0.000300
  final train MSE=0.000299  test MSE=0.000341  (predicting 0 gives 0.3386)
  query attention on the correct slot: mean weight=0.503 (chance=0.167),
  argmax correct 100.0% of test sequences

== attention weights for one test sequence ==
  query asks for key 2, stored in slot 1; true value=-0.618, predicted=-0.610
       slot0  slot1  slot2  slot3  slot4  query
slot0 @ 1.00   0.00   0.00   0.00   0.00   0.00
slot1   0.03 @ 0.97   0.00   0.00   0.00   0.00
...
query   0.01 + 0.51   0.01   0.01   0.00 = 0.46
```

The heatmap is worth reading: each memory slot mostly attends to
itself, and the query splits its weight between the matching slot
(0.51) and itself (0.46) — the correct slot is always the argmax,
but the model never needs a perfectly sharp one-hot lookup to get
the value right. That gap between "argmax correct" and "weight = 1"
is a real property of trained attention, left visible on purpose.

## Quick start

```bash
pip install numpy                     # the only dependency
python3 -m attention_lab demo         # gradcheck + retrieval + heatmap (~4 s)
python3 -m attention_lab gradcheck
python3 -m attention_lab retrieval --epochs 400
python3 -m attention_lab visualize
python3 examples/demo.py              # same as `demo`
python3 -m unittest discover -s tests # 39 tests
```

## How it works

Attention lets every position build its output as a weighted sum of
value vectors, where the weights come from matching its query against
every position's key:

```text
Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V
Q = X Wq + bq      K = X Wk + bk      V = X Wv + bv
head_h = Attention(Q_h, K_h, V_h)     out = concat(heads) Wo + bo
```

The `1/sqrt(d_k)` scale matters: dot products of `d_k`-dimensional
unit-variance vectors have variance `d_k`, so without scaling the
softmax saturates and gradients vanish as heads get wider.

- `attention_lab/core.py` — numerically stable softmax (row-max
  subtraction), masked softmax (masked positions get exactly 0; a
  fully masked row returns zeros, not NaNs), scaled dot-product
  attention, and the mask builders: `causal_mask` (no peeking at the
  future), `padding_mask` (ignore pad tokens), `combine_masks`.
  Masks are boolean *allowed* masks throughout.
- `attention_lab/layer.py` — `SelfAttention`: Q/K/V projections,
  head split/merge, output projection, and the manual backward:
  `dA = dContext V^T`, `dV = A^T dContext`, softmax Jacobian
  `dS = A * (dA - <dA, A>)` (masked scores get zero gradient
  automatically because `A = 0` there), `dQ = dS K`, `dK = dS^T Q`,
  then the three projection paths sum into `dX`.
- `attention_lab/gradcheck.py` — central finite differences over
  every parameter and input entry for the probe loss
  `L = sum(forward(X) * G)`.
- `attention_lab/data.py` — the needle-retrieval task: 5 memory
  slots (one-hot key + scalar value) and a query slot repeating one
  key; the target is the value stored under it.
- `attention_lab/training.py` — hand-written Adam; trains the
  attention projections plus a scalar readout on the query slot.
  One head is used for retrieval so the learned weights stay directly
  interpretable; the layer itself is multi-head (the gradient check
  exercises 2 heads, the tests up to 4).
- `attention_lab/visualize.py` — ASCII attention heatmap with the
  exact weights printed in every cell.

One property the tests pin down: without masks or positional
information, self-attention is **permutation-equivariant** — shuffle
the input positions and the outputs shuffle identically. Attention
alone has no notion of order; that is precisely why Transformers add
positional encodings.

## What this is not

- Not a full Transformer: no positional encoding, feed-forward
  blocks, residual connections, or layer norm — this repo isolates
  the attention mechanism itself.
- Not fast: plain numpy matmuls, no fused kernels. The point is that
  every number can be traced back to a line of code.
- The retrieval encoding is hand-designed (one-hot keys); learning
  embeddings from raw tokens is a separate step.

## References

Background and sources are collected in
[`docs/RESEARCH.md`](docs/RESEARCH.md) — Vaswani et al. (2017) for
the mechanism, Bahdanau et al. (2015) and Luong et al. (2015) for
the attention that came before it, and Kingma & Ba (2014) for Adam.

## License

MIT — see [`LICENSE`](LICENSE).
