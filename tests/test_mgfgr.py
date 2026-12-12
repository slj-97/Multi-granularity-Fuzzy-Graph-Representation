"""Regression checks for the manuscript construction and its recovery rule."""
from fractions import Fraction
import unittest
import numpy as np
from mgfgr import mgfgr_fusion, max_min_closure, single_granularity_vector
from run_section5_2 import fuzzy_cmeans
from mgfgr import _other_neighbors, gaussian_similarity, decode_reciprocal


class GraphAndRecoveryTests(unittest.TestCase):
    def test_exclude_identity_even_when_zero_distances_tie(self):
        X = np.array([[0.], [0.], [1.], [2.]])
        d = np.abs(X - X.T)
        for k in (1, 2, 3):
            for i, row in enumerate(_other_neighbors(d, k)):
                self.assertNotIn(i, row)
                self.assertEqual(len(set(row)), k)
                self.assertEqual(len(row), k)
        self.assertEqual(gaussian_similarity(X, n_neighbors=1)[0, 1], 1.)

    def test_iris_duplicate_edge(self):
        from sklearn.datasets import load_iris
        from sklearn.preprocessing import MinMaxScaler
        X = MinMaxScaler().fit_transform(load_iris().data)
        np.testing.assert_array_equal(X[101], X[142])
        self.assertEqual(gaussian_similarity(X)[101, 142], 1.)

    def test_rule_without_weight_table_or_layer_count(self):
        A = np.array([[1., 1., 0.], [1., 1., 0.], [0., 0., 1.]])
        for cuts in ([A], [A, np.eye(3)], [np.ones((3,3)), A, np.eye(3)]):
            weights = [Fraction(1, len(np.unique(M, axis=0))) for M in cuts]
            b = .499 * float(min(weights))
            for sign in (np.ones_like(A), -np.ones_like(A), np.sign(np.arange(9).reshape(3,3)-4)):
                Y = np.empty_like(A)
                for ij in np.ndindex(A.shape):
                    v = sum((w for w, M in zip(weights, cuts) if M[ij]), Fraction())
                    # Round endpoints inward so the stored observation obeys b.
                    y = float(v + int(sign[ij]) * Fraction(b))
                    if abs(Fraction(y) - v) > Fraction(b):
                        y = float(np.nextafter(y, float(v)))
                    self.assertLessEqual(abs(Fraction(y) - v), Fraction(b))
                    Y[ij] = y
                np.testing.assert_array_equal(list(decode_reciprocal(Y, b)), cuts)

    def test_rule_does_not_invent_a_final_layer(self):
        # A rounded-down prefix plus b used to leave a spurious diagonal.
        A = np.eye(3)
        A[0, 1] = A[1, 0] = 1
        Y = A / 2
        b = .0005
        np.fill_diagonal(Y, .8338333333333333)
        self.assertLess(abs(Fraction(float(Y[0, 0])) - Fraction(5, 6)), Fraction(b))
        np.testing.assert_array_equal(list(decode_reciprocal(Y, b)), [A, np.eye(3)])

    def test_rule_preserves_one_ulp_separation(self):
        # The stored b is strictly below 1/6. Rounding 1+b up hides layer 2.
        b = 1 / 6
        Y = np.ones((3, 3))
        np.fill_diagonal(Y, 7 / 6)
        self.assertLess(Fraction(b), Fraction(1, 6))
        self.assertLess(abs(Fraction(float(Y[0, 0])) - Fraction(4, 3)), Fraction(b))
        np.testing.assert_array_equal(list(decode_reciprocal(Y, b)),
                                      [np.ones_like(Y), np.eye(3)])

    def test_rule_excludes_exact_ties(self):
        b = .125
        Y = np.array([[1.625, 1.125], [1.125, 1.625]])
        np.testing.assert_array_equal(list(decode_reciprocal(Y, b)),
                                      [np.ones_like(Y), np.eye(2)])
        np.testing.assert_array_equal(list(decode_reciprocal(np.eye(2)/2, 0)),
                                      [np.eye(2)])

    def test_rule_boundary_collision(self):
        A = np.array([[1., 1., 0.], [1., 1., 0.], [0., 0., 1.]])
        B = A[::-1, ::-1]
        Y = (A+B)/4
        self.assertFalse(np.array_equal(A,B))
        for M in (A,B):
            self.assertEqual(np.max(abs(Y-M/2)), .25)

    def test_rule_invalid_inputs(self):
        for Y,b in [(np.eye(2), -1.), (np.zeros((2,2)), 0.),
                    (np.array([[1,1],[0,1]]), 0.), (np.ones((2,3)), 0.)]:
            with self.assertRaises(ValueError):
                list(decode_reciprocal(Y,b))


class FuzzyCMeansTests(unittest.TestCase):
    def test_convergence_accepts_updated_memberships(self):
        X = np.array([[0.], [.1], [2.], [2.1]])
        # An intentionally loose tolerance stops after exactly one update.
        # The answer must be the new assignment, even on this early return.
        U = np.random.RandomState(0).rand(len(X), 2)
        U /= U.sum(axis=1, keepdims=True)
        centers = np.average(X[:, 0, None] * np.ones_like(U), axis=0, weights=U**2)
        expected = np.argmin(np.abs(X - centers), axis=1)
        self.assertFalse(np.array_equal(expected, U.argmax(axis=1)))
        np.testing.assert_array_equal(fuzzy_cmeans(X, 2, tol=2.), expected)
        np.testing.assert_array_equal(fuzzy_cmeans(X, 2, max_iter=1, tol=0.), expected)


class FusionRegressionTests(unittest.TestCase):
    def setUp(self):
        self.E = np.array([[1, .8, .2], [.8, 1, .2], [.2, .2, 1]])

    def test_one_block_layer_is_included(self):
        np.testing.assert_array_equal(mgfgr_fusion(self.E, [0]), np.ones((3, 3)))

    def test_distinct_thresholds_with_same_partition_count_once(self):
        np.testing.assert_array_equal(mgfgr_fusion(self.E, [.5]),
                                      mgfgr_fusion(self.E, [.6, .5, .5]))

    def test_repeated_one_block_layer_counted_once(self):
        np.testing.assert_array_equal(mgfgr_fusion(self.E, [0, .1, .5]),
                                      mgfgr_fusion(self.E, [0, .5]))

    def test_single_object_endpoint(self):
        np.testing.assert_array_equal(mgfgr_fusion(np.ones((1, 1)), [0, 1]), [[1]])

    def test_invalid_threshold_sets(self):
        for thresholds in ([], [-.1], [1.1], [np.nan]):
            with self.subTest(thresholds=thresholds), self.assertRaises(ValueError):
                mgfgr_fusion(self.E, thresholds)

    def test_first_paper_example(self):
        groups = np.array([0, 0, 0, 1, 1, 1])
        E = np.where(groups[:, None] == groups[None, :], .9, .7)
        np.fill_diagonal(E, 1)
        V = mgfgr_fusion(E, [.7, .85, .95])
        np.testing.assert_allclose(V[0], [5/3, 3/2, 3/2, 1, 1, 1])
        self.assertGreaterEqual(np.linalg.eigvalsh(V).min(), -1e-12)

    def test_second_paper_example_and_all_recovered_cuts(self):
        S = np.array([[1,.90,.60,.30,.32,.28], [.90,1,.85,.34,.35,.30],
                      [.60,.85,1,.45,.38,.33], [.30,.34,.45,1,.88,.58],
                      [.32,.35,.38,.88,1,.84], [.28,.30,.33,.58,.84,1]])
        E = max_min_closure(S)
        thresholds = [.45, .84, .85, .88, .90]
        V = mgfgr_fusion(E, thresholds)
        np.testing.assert_allclose(V[0], [137/60, 137/60, 11/6, 1, 1, 1])
        prefix = np.cumsum([1, 1/2, 1/3, 1/4, 1/5])
        np.testing.assert_allclose(np.unique(V), prefix)
        for cutoff, lam in zip(prefix, thresholds):
            np.testing.assert_array_equal(V >= cutoff - 1e-12,
                                          single_granularity_vector(E, lam).astype(bool))
        np.testing.assert_allclose(mgfgr_fusion(E, [.40] + thresholds), V)


if __name__ == '__main__':
    unittest.main()
