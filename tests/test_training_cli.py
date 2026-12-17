"""Tests for the retrieval data, training loop, CLI, and heatmap."""

import contextlib
import io
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from attention_lab.cli import main
from attention_lab.data import make_retrieval_dataset
from attention_lab.training import Adam, train_retrieval
from attention_lab.visualize import heatmap


class TestRetrievalData(unittest.TestCase):
    def test_shapes(self):
        X, y, meta = make_retrieval_dataset(10, n_keys=5, seed=0)
        self.assertEqual(X.shape, (10, 6, 8))
        self.assertEqual(y.shape, (10,))
        self.assertEqual(meta["match_slot"].shape, (10,))

    def test_query_key_matches_stored_slot(self):
        X, y, meta = make_retrieval_dataset(50, n_keys=5, seed=1)
        for i in range(50):
            slot = meta["match_slot"][i]
            # value stored at the matched slot is the target
            self.assertAlmostEqual(X[i, slot, 5], y[i])
            # query repeats that slot's one-hot key
            np.testing.assert_array_equal(X[i, -1, :5], X[i, slot, :5])
            # query flag only on the last position
            self.assertEqual(X[i, -1, 6], 1.0)
            np.testing.assert_array_equal(X[i, :-1, 6], np.zeros(5))

    def test_keys_are_unique_per_sequence(self):
        X, _, _ = make_retrieval_dataset(20, n_keys=5, seed=2)
        for i in range(20):
            np.testing.assert_array_equal(
                X[i, :5, :5].sum(axis=0), np.ones(5)
            )

    def test_deterministic_for_seed(self):
        X1, y1, _ = make_retrieval_dataset(8, seed=3)
        X2, y2, _ = make_retrieval_dataset(8, seed=3)
        np.testing.assert_array_equal(X1, X2)
        np.testing.assert_array_equal(y1, y2)


class TestTraining(unittest.TestCase):
    def test_adam_reduces_quadratic(self):
        params = {"w": np.array([3.0, -2.0])}
        opt = Adam(params, lr=0.1)
        for _ in range(200):
            opt.step({"w": 2.0 * params["w"]})
        np.testing.assert_allclose(params["w"], np.zeros(2), atol=0.05)

    def test_retrieval_is_learned(self):
        result = train_retrieval(epochs=400)
        # Far better than predicting 0 (~0.34), on held-out sequences.
        self.assertLess(result["test_mse"], 0.01)
        self.assertLess(result["test_mse"], result["baseline_mse"] / 50)
        # The query's largest attention weight is the correct slot.
        self.assertGreater(result["argmax_hit"], 0.95)
        self.assertGreater(result["focus"], 2 * result["chance_focus"])

    def test_loss_decreases(self):
        result = train_retrieval(epochs=200)
        losses = [loss for _, loss in result["history"]]
        self.assertLess(losses[-1], losses[0] / 10)


class TestCliAndHeatmap(unittest.TestCase):
    def test_cli_gradcheck(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["gradcheck"])
        self.assertIn("max_abs_err", buf.getvalue())

    def test_cli_retrieval_short(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["retrieval", "--epochs", "5"])
        self.assertIn("needle retrieval", buf.getvalue())

    def test_heatmap_renders_labels_and_values(self):
        text = heatmap(np.eye(2), ["a", "b"], ["x", "y"])
        self.assertIn("a", text)
        self.assertIn("1.00", text)
        self.assertEqual(len(text.splitlines()), 3)

    def test_heatmap_rejects_non_2d(self):
        with self.assertRaises(ValueError):
            heatmap(np.zeros((2, 2, 2)))


if __name__ == "__main__":
    unittest.main()
