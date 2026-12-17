"""Command-line interface: ``python3 -m attention_lab <command>``."""

from __future__ import annotations

import argparse

import numpy as np

from .core import causal_mask, combine_masks, padding_mask
from .gradcheck import gradient_check
from .layer import SelfAttention
from .training import train_retrieval
from .visualize import heatmap


def cmd_gradcheck() -> None:
    rng = np.random.default_rng(7)
    layer = SelfAttention(d_model=8, n_heads=2, rng=rng)
    X = rng.normal(size=(2, 5, 8))
    mask = combine_masks(causal_mask(5), padding_mask(np.array([5, 3]), 5))
    result = gradient_check(layer, X, mask)
    print("== gradient check (manual backward vs central finite differences) ==")
    print(f"  layer: d_model=8, heads=2, batch=2, seq=5, causal+padding mask")
    print(f"  checked {result['checked']} scalar gradients, eps={result['eps']:g}")
    for name, err in result["per_tensor"].items():
        print(f"    dL/d{name:<4} max_abs_err={err:.3e}")
    print(f"  overall max_abs_err={result['max_abs_err']:.3e}")


def cmd_retrieval(epochs: int) -> dict:
    print("== needle retrieval: learn to copy the value stored under a key ==")
    result = train_retrieval(epochs=epochs)
    print(f"  model: 1 attention layer (d_model=8, heads=1) + scalar readout, "
          f"{result['n_params']} parameters")
    print(f"  data: 512 train / 512 test sequences, 5 memory slots + 1 query")
    for epoch, loss in result["history"]:
        print(f"  epoch {epoch:>4}  train MSE={loss:.6f}")
    print(f"  final train MSE={result['train_mse']:.6f}  "
          f"test MSE={result['test_mse']:.6f}  "
          f"(predicting 0 gives {result['baseline_mse']:.4f})")
    print(f"  query attention on the correct slot: "
          f"mean weight={result['focus']:.3f} "
          f"(chance={result['chance_focus']:.3f}), "
          f"argmax correct {result['argmax_hit']:.1%} of test sequences")
    return result


def cmd_visualize(result: dict | None = None) -> None:
    if result is None:
        result = train_retrieval(epochs=400)
    model, X, y, meta = (result["model"], result["X_test"],
                         result["y_test"], result["meta_test"])
    pred, weights = model.predict(X[:1])
    w = weights[0].mean(axis=0)  # average heads -> (T, T)
    labels = [f"slot{i}" for i in range(5)] + ["query"]
    print("== attention weights for one test sequence ==")
    print(f"  query asks for key {meta['query_key'][0]}, stored in "
          f"slot {meta['match_slot'][0]}; true value={y[0]:+.3f}, "
          f"predicted={pred[0]:+.3f}")
    print(heatmap(w, row_labels=labels, col_labels=labels))
    print("  read the last row: the largest weight sits on the matching slot,")
    print("  and every row is causal (no weight above the diagonal).")


def cmd_demo() -> None:
    cmd_gradcheck()
    print()
    result = cmd_retrieval(epochs=400)
    print()
    cmd_visualize(result)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="attention_lab",
        description="Self-attention from scratch (numpy only).",
    )
    parser.add_argument(
        "command", nargs="?", default="demo",
        choices=["demo", "gradcheck", "retrieval", "visualize"],
    )
    parser.add_argument("--epochs", type=int, default=400,
                        help="training epochs for retrieval (default 400)")
    args = parser.parse_args(argv)
    if args.command == "demo":
        cmd_demo()
    elif args.command == "gradcheck":
        cmd_gradcheck()
    elif args.command == "retrieval":
        cmd_retrieval(args.epochs)
    elif args.command == "visualize":
        cmd_visualize()
