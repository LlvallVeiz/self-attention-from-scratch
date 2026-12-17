"""Tests for the attention primitives in attention_lab.core."""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from attention_lab.core import (
    causal_mask,
    combine_masks,
    masked_softmax,
    padding_mask,
    scaled_dot_product_attention,
    softmax,
)


class TestSoftmax(unittest.TestCase):
    def test_rows_sum_to_one(self):
        rng = np.random.default_rng(0)
        w = softmax(rng.normal(size=(4, 7)))
        np.testing.assert_allclose(w.sum(axis=-1), np.ones(4), atol=1e-12)

    def test_shift_invariance(self):
        x = np.array([[1.0, 2.0, 3.0]])
        np.testing.assert_allclose(softmax(x), softmax(x + 100.0), atol=1e-12)

    def test_large_logits_do_not_overflow(self):
        w = softmax(np.array([[1000.0, 1001.0, 999.0]]))
        self.assertTrue(np.all(np.isfinite(w)))
        self.assertEqual(int(np.argmax(w)), 1)

    def test_uniform_for_equal_logits(self):
        w = softmax(np.zeros((2, 4)))
        np.testing.assert_allclose(w, np.full((2, 4), 0.25))


class TestMaskedSoftmax(unittest.TestCase):
    def test_masked_positions_are_exactly_zero(self):
        scores = np.array([[1.0, 5.0, 2.0]])
        mask = np.array([[True, False, True]])
        w = masked_softmax(scores, mask)
        self.assertEqual(w[0, 1], 0.0)
        self.assertAlmostEqual(w.sum(), 1.0, places=12)

    def test_fully_masked_row_is_zero_not_nan(self):
        w = masked_softmax(np.array([[1.0, 2.0]]), np.array([[False, False]]))
        np.testing.assert_array_equal(w, np.zeros((1, 2)))

    def test_no_mask_matches_plain_softmax(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=(3, 5))
        np.testing.assert_allclose(masked_softmax(x), softmax(x))


class TestScaledDotProduct(unittest.TestCase):
    def test_identity_attention_copies_values(self):
        # Huge self-similarity -> weights ~ identity -> output ~ V.
        T, d = 4, 4
        Q = K = 10.0 * np.eye(T)
        V = np.arange(T * 2, dtype=float).reshape(T, 2)
        out, w = scaled_dot_product_attention(Q, K, V)
        np.testing.assert_allclose(out, V, atol=1e-6)
        np.testing.assert_allclose(np.diag(w), np.ones(T), atol=1e-6)

    def test_output_is_convex_combination_of_values(self):
        rng = np.random.default_rng(2)
        Q, K, V = (rng.normal(size=(6, 8)) for _ in range(3))
        out, w = scaled_dot_product_attention(Q, K, V)
        np.testing.assert_allclose(w.sum(axis=-1), np.ones(6), atol=1e-12)
        self.assertTrue(np.all(out >= V.min(axis=0) - 1e-9))
        self.assertTrue(np.all(out <= V.max(axis=0) + 1e-9))

    def test_scaling_keeps_scores_moderate(self):
        # With d_k=512 unscaled dot products of unit-variance vectors
        # have std ~sqrt(512); the scaled version should stay ~1.
        rng = np.random.default_rng(3)
        Q = rng.normal(size=(200, 512))
        K = rng.normal(size=(200, 512))
        _, w = scaled_dot_product_attention(Q, K, np.eye(200))
        # No row collapses onto a single key.
        self.assertLess(w.max(), 0.99)

    def test_shape_mismatch_raises(self):
        with self.assertRaises(ValueError):
            scaled_dot_product_attention(
                np.zeros((2, 4)), np.zeros((3, 5)), np.zeros((3, 4))
            )
        with self.assertRaises(ValueError):
            scaled_dot_product_attention(
                np.zeros((2, 4)), np.zeros((3, 4)), np.zeros((4, 4))
            )

    def test_batched_shapes(self):
        rng = np.random.default_rng(4)
        Q = rng.normal(size=(2, 3, 5, 4))
        K = rng.normal(size=(2, 3, 6, 4))
        V = rng.normal(size=(2, 3, 6, 7))
        out, w = scaled_dot_product_attention(Q, K, V)
        self.assertEqual(out.shape, (2, 3, 5, 7))
        self.assertEqual(w.shape, (2, 3, 5, 6))


class TestMasks(unittest.TestCase):
    def test_causal_mask_is_lower_triangular(self):
        m = causal_mask(4)
        expected = np.array([
            [True, False, False, False],
            [True, True, False, False],
            [True, True, True, False],
            [True, True, True, True],
        ])
        np.testing.assert_array_equal(m, expected)

    def test_causal_mask_blocks_future_weights(self):
        rng = np.random.default_rng(5)
        X = rng.normal(size=(6, 8))
        _, w = scaled_dot_product_attention(X, X, X, causal_mask(6))
        np.testing.assert_array_equal(np.triu(w, k=1), np.zeros((6, 6)))

    def test_padding_mask_shape_and_content(self):
        m = padding_mask(np.array([3, 1]), max_len=4)
        self.assertEqual(m.shape, (2, 1, 1, 4))
        np.testing.assert_array_equal(
            m[:, 0, 0], [[True, True, True, False], [True, False, False, False]]
        )

    def test_combine_masks_and_none(self):
        combined = combine_masks(causal_mask(3), padding_mask(np.array([2]), 3))
        self.assertEqual(combined.shape, (1, 1, 3, 3))
        self.assertFalse(combined[0, 0, 2, 2])  # padding key blocked
        self.assertIsNone(combine_masks(None, None))
        np.testing.assert_array_equal(
            combine_masks(None, causal_mask(2)), causal_mask(2)
        )


if __name__ == "__main__":
    unittest.main()
