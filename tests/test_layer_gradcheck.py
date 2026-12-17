"""Tests for the SelfAttention layer and its hand-derived backward."""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from attention_lab.core import causal_mask, combine_masks, padding_mask
from attention_lab.gradcheck import gradient_check
from attention_lab.layer import SelfAttention


class TestLayerForward(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(11)

    def test_output_and_weight_shapes(self):
        layer = SelfAttention(d_model=12, n_heads=3, rng=self.rng)
        X = self.rng.normal(size=(2, 7, 12))
        out, w = layer.forward(X)
        self.assertEqual(out.shape, (2, 7, 12))
        self.assertEqual(w.shape, (2, 3, 7, 7))
        np.testing.assert_allclose(
            w.sum(axis=-1), np.ones((2, 3, 7)), atol=1e-12
        )

    def test_d_model_must_divide_by_heads(self):
        with self.assertRaises(ValueError):
            SelfAttention(d_model=10, n_heads=3)

    def test_bad_input_shape_raises(self):
        layer = SelfAttention(d_model=8, n_heads=2, rng=self.rng)
        with self.assertRaises(ValueError):
            layer.forward(np.zeros((4, 8)))       # missing batch axis
        with self.assertRaises(ValueError):
            layer.forward(np.zeros((2, 4, 6)))    # wrong d_model

    def test_causal_mask_zeroes_future(self):
        layer = SelfAttention(d_model=8, n_heads=2, rng=self.rng)
        X = self.rng.normal(size=(1, 6, 8))
        _, w = layer.forward(X, causal_mask(6))
        future = np.triu(np.ones((6, 6), dtype=bool), k=1)
        np.testing.assert_array_equal(w[0, :, future], 0.0)

    def test_padding_keys_get_no_weight(self):
        layer = SelfAttention(d_model=8, n_heads=1, rng=self.rng)
        X = self.rng.normal(size=(2, 5, 8))
        mask = combine_masks(causal_mask(5), padding_mask(np.array([5, 2]), 5))
        _, w = layer.forward(X, mask)
        np.testing.assert_array_equal(w[1, 0, :, 2:], 0.0)

    def test_permutation_equivariance_without_mask(self):
        # Self-attention without positional information or masks treats
        # the sequence as a set: permuting inputs permutes outputs the
        # same way.  (This is exactly why Transformers add positional
        # encodings.)
        layer = SelfAttention(d_model=8, n_heads=2, rng=self.rng)
        X = self.rng.normal(size=(1, 6, 8))
        perm = np.array([3, 0, 5, 1, 4, 2])
        out, _ = layer.forward(X)
        out_perm, _ = layer.forward(X[:, perm, :])
        np.testing.assert_allclose(out_perm, out[:, perm, :], atol=1e-10)

    def test_backward_before_forward_raises(self):
        layer = SelfAttention(d_model=8, n_heads=2, rng=self.rng)
        with self.assertRaises(RuntimeError):
            layer.backward(np.zeros((1, 3, 8)))

    def test_parameter_count(self):
        layer = SelfAttention(d_model=8, n_heads=2, rng=self.rng)
        # 4 projections x (8x8 weights + 8 biases)
        self.assertEqual(layer.num_parameters(), 4 * (64 + 8))


class TestGradientCheck(unittest.TestCase):
    """The backward pass is verified, not trusted."""

    def test_gradcheck_multihead_with_masks(self):
        rng = np.random.default_rng(7)
        layer = SelfAttention(d_model=8, n_heads=2, rng=rng)
        X = rng.normal(size=(2, 5, 8))
        mask = combine_masks(causal_mask(5), padding_mask(np.array([5, 3]), 5))
        result = gradient_check(layer, X, mask)
        self.assertEqual(result["checked"], 368)
        self.assertLess(result["max_abs_err"], 1e-7)

    def test_gradcheck_single_head_no_mask(self):
        rng = np.random.default_rng(13)
        layer = SelfAttention(d_model=6, n_heads=1, rng=rng)
        X = rng.normal(size=(3, 4, 6))
        result = gradient_check(layer, X)
        self.assertLess(result["max_abs_err"], 1e-7)

    def test_gradcheck_four_heads(self):
        rng = np.random.default_rng(17)
        layer = SelfAttention(d_model=8, n_heads=4, rng=rng)
        X = rng.normal(size=(2, 4, 8))
        result = gradient_check(layer, X, causal_mask(4))
        self.assertLess(result["max_abs_err"], 1e-7)

    def test_every_tensor_checked(self):
        rng = np.random.default_rng(19)
        layer = SelfAttention(d_model=4, n_heads=1, rng=rng)
        X = rng.normal(size=(1, 3, 4))
        result = gradient_check(layer, X)
        self.assertEqual(
            set(result["per_tensor"]),
            {"Wq", "bq", "Wk", "bk", "Wv", "bv", "Wo", "bo", "X"},
        )
        for name, err in result["per_tensor"].items():
            self.assertLess(err, 1e-7, name)


if __name__ == "__main__":
    unittest.main()
