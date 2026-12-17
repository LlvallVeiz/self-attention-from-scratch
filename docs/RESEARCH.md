# Research notes: self-attention

## Why attention exists

Sequence models before attention compressed an entire input into a
single fixed-size vector (the final hidden state of an RNN encoder),
which becomes an information bottleneck for long inputs. Attention
removes the bottleneck: instead of one summary vector, every output
position gets to look back at *all* input positions and take a
weighted average, with weights computed from content similarity.
Self-attention applies the same idea within a single sequence, so
every position's representation is built from every other position —
with no recurrence, which makes it fully parallel across positions
and gives constant-length paths between any two positions.

## The mechanism implemented here

Scaled dot-product attention (Vaswani et al., 2017):

```text
Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V
```

- **Queries, keys, values** are three learned linear projections of
  the input. A position's query says what it is looking for, its key
  says what it contains, and its value is what it hands over when
  attended to. Separating keys from values is what lets a position
  be *found* by one feature and *read* for another — in the
  retrieval demo, slots are found by their one-hot key and read for
  their stored scalar.
- **The `1/sqrt(d_k)` scale**: if query/key components are
  independent with unit variance, their dot product has variance
  `d_k`. For large `d_k` the softmax inputs grow, the softmax
  saturates toward one-hot, and gradients through it vanish.
  Dividing by `sqrt(d_k)` restores unit variance. The test
  `test_scaling_keeps_scores_moderate` demonstrates the effect at
  `d_k = 512`.
- **Multi-head attention** runs several attention operations in
  parallel on slices of the model dimension and concatenates them,
  letting different heads track different relations (e.g. syntax vs
  coreference in language models). This repo's layer supports any
  head count dividing `d_model`; the retrieval demo uses one head so
  the learned weights can be read directly.
- **Masks** restrict which positions may be attended to. The causal
  mask (position *i* sees only positions ≤ *i*) is what makes
  decoder self-attention autoregressive — without it, a language
  model could read the token it is supposed to predict. The padding
  mask stops real tokens from attending to pad tokens in a batched,
  variable-length input. Both are boolean "allowed" masks here and
  combine by logical AND.

## The backward pass

No autograd is used; gradients are derived by hand in
`attention_lab/layer.py`. The only non-obvious step is the softmax
Jacobian. For `A = softmax(S)` row-wise and upstream gradient `dA`:

```text
dS = A * (dA - sum(dA * A, axis=-1, keepdims=True))
```

Masked positions have `A = 0`, so their score gradient is exactly
zero with no special-casing — the mask is enforced in the backward
pass by the same zeros that enforce it in the forward pass. Every
analytic gradient (all projections, biases, and the input) is
checked against central finite differences in
`attention_lab/gradcheck.py`; observed agreement is ~1e-9 in
float64, consistent with finite-difference truncation error at
`eps = 1e-6`.

## The retrieval task

The demo task is a minimal associative-recall / needle-retrieval
problem: store values under keys, then query by key. It is chosen
because it *cannot* be solved by position-wise processing — the
answer's location depends on the query's content — so a model that
solves it must genuinely be doing content-based lookup. The learned
solution is interpretable: memory slots attend mostly to themselves,
and the query puts its largest weight on the matching slot (argmax
correct on 100% of held-out sequences, mean weight ≈ 0.50 against a
chance level of 1/6). The weight is not 1.0 because the readout can
extract the value from a soft mixture; sharpness is sufficient for
retrieval, not necessary. This mirrors a broader observation in
interpretability work that attention weights are an imperfect
explanation of model behaviour even when the task is solved.

## What is deliberately left out

Positional encodings (attention is permutation-equivariant without
them — pinned down by a test), feed-forward blocks, residual
connections, layer normalisation, dropout, and cross-attention. Each
is a separate mechanism; this repo isolates attention itself.

## References

1. Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L.,
   Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). *Attention Is
   All You Need.* NeurIPS 2017. https://arxiv.org/abs/1706.03762
2. Bahdanau, D., Cho, K., & Bengio, Y. (2015). *Neural Machine
   Translation by Jointly Learning to Align and Translate.* ICLR
   2015. https://arxiv.org/abs/1409.0473
3. Luong, M.-T., Pham, H., & Manning, C. D. (2015). *Effective
   Approaches to Attention-based Neural Machine Translation.*
   EMNLP 2015. https://arxiv.org/abs/1508.04025
4. Shaw, P., Uszkoreit, J., & Vaswani, A. (2018). *Self-Attention
   with Relative Position Representations.* NAACL 2018.
   https://arxiv.org/abs/1803.02155
5. Kingma, D. P., & Ba, J. (2014). *Adam: A Method for Stochastic
   Optimization.* https://arxiv.org/abs/1412.6980
6. Rush, A. (2018). *The Annotated Transformer.*
   https://nlp.seas.harvard.edu/annotated-transformer/
7. Karpathy, A. *nanoGPT* — a minimal GPT implementation; useful
   for seeing this same attention block inside a full language
   model. https://github.com/karpathy/nanoGPT
