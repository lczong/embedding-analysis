"""Small counterexamples for weighting, ties, split leakage, and paired uncertainty."""
import unittest
import numpy as np
import pandas as pd

from embedding_analysis.experiments.held_out.bootstrap import calibration_family_bootstrap, family_draws, summarize_family
from embedding_analysis.experiments.held_out.neighbors import centroid_neighbors, protein_index, protein_neighbors
from embedding_analysis.experiments.held_out.centroid_nae import centroids, score_queries
from embedding_analysis.experiments.held_out.rejection import tradeoff_curve, weighted_cdf
from embedding_analysis.experiments.held_out.splits import make_splits


def meta(ids, families, parents=None):
    return pd.DataFrame(dict(sequence_id=ids, cazy_family=families,
                             cazy_class=parents if parents is not None else ["P"]*len(ids)))


class StatisticsTests(unittest.TestCase):
    def test_split_is_order_invariant_singleton_evaluation_and_unknown_excluded(self):
        data = dict(train=meta(["r1", "r2"], ["A", "B"]), held_out=meta(["h"], ["C"]),
                    test=meta(["t1", "t2", "t3", "t4", "t5"], ["A", "A", "A", "B", "C"]))
        _, roles = make_splits(data)
        reversed_data = {k: v.iloc[::-1].reset_index(drop=True) for k, v in data.items()}
        _, other = make_splits(reversed_data)
        for role in roles:
            self.assertEqual(roles[role].sequence_id.tolist(), other[role].sequence_id.tolist())
        self.assertEqual(len(roles["calibration"]), 1)
        self.assertIn("t4", roles["known_evaluation"].sequence_id.tolist())
        self.assertEqual(roles["excluded_nonknown_test"].sequence_id.tolist(), ["t5"])

    def test_split_rejects_train_heldout_family_leakage(self):
        data = dict(train=meta(["r"], ["A"]), held_out=meta(["h"], ["A"]),
                    test=meta(["t1", "t2"], ["A", "A"]))
        with self.assertRaises(ValueError):
            make_splits(data)

    def test_centroids_not_renormalized_and_held_queries_not_collapsed(self):
        train = meta(["a", "b", "c"], ["A", "A", "B"], ["P", "P", "Q"])
        centers, known = centroids(np.array([[1., 0.], [0., 1.], [-1., 0.]], np.float32), train)
        np.testing.assert_allclose(centers, [[.5, .5], [-1, 0]])
        held = meta(["q1", "q2"], ["H", "H"], ["P", "P"])
        order, _ = centroid_neighbors(np.array([[1., 0.], [-1., 0.]], np.float32), centers, 2)
        scores = score_queries(held, known.cazy_class, order, [1, 2])
        np.testing.assert_array_equal(scores.support_M1, [1, 0])
        np.testing.assert_array_equal(scores.support_M2, [.5, .5])
        # N=2, M_parent=1: h=1 -> 1, h=0 -> -1; M=2 takes every candidate and is undefined.
        np.testing.assert_array_equal(scores.nae_M1, [1, -1])
        self.assertTrue(scores.nae_M2.isna().all())

    def test_centroid_tie_uses_stable_family_order(self):
        order, _ = centroid_neighbors(np.array([[0., 0.]]), np.array([[1., 0.], [-1., 0.]]), 2)
        np.testing.assert_array_equal(order, [[0, 1]])

    def test_protein_score_is_kth_distance_not_mean(self):
        reference = np.array([[0., 0.], [2., 0.], [7., 0.]], np.float32)
        queries = np.array([[0., 0.]], np.float32)
        distances, _, _ = protein_neighbors(protein_index(reference, 1), queries, reference, 2)
        self.assertEqual(float(distances[0, -1]), 2.)
        self.assertNotEqual(float(distances.mean()), float(distances[0, -1]))

    def test_threshold_ties_accepted_and_known_protein_weights(self):
        np.testing.assert_allclose(weighted_cdf(np.array([1., 2., 2., 4.]), np.ones(4), [2.]), [.75])
        score = np.array([1., 2., 2., 4.])
        threshold = np.quantile(score, .5, method="higher")
        self.assertEqual(float((score > threshold).mean()), .25)

    def test_macro_rejection_not_protein_weighted(self):
        known = meta(["k1", "k2"], ["K", "K"]).assign(score=[0., 2.])
        held = meta(["h1", "h2", "h3", "h4"], ["A", "B", "B", "B"]).assign(score=[3., 0., 0., 0.])
        curve, _ = tradeoff_curve(known, held, 1.)
        point = curve[curve.threshold.eq(1.)].iloc[0]
        self.assertAlmostEqual(point.heldout_rejection, .5)
        self.assertNotEqual(point.heldout_rejection, float((held.score > 1).mean()))

    def test_identical_models_have_zero_paired_bootstrap_difference(self):
        cal = meta(["a", "b", "c", "d"], ["A", "A", "B", "B"]).assign(score=[1., 2., 3., 4.])
        held = meta(["h1", "h2"], ["H1", "H2"]).assign(score=[2., 5.])
        rates, thresholds, isolation = calibration_family_bootstrap({"x": cal, "y": cal}, {"x": held, "y": held},
                                                          ["x", "y"], .95, 30, 42)
        np.testing.assert_array_equal(rates[:, 0], rates[:, 1])
        np.testing.assert_array_equal(thresholds[:, 0], thresholds[:, 1])
        np.testing.assert_array_equal(isolation[:, 0], isolation[:, 1])
        stats = summarize_family(np.zeros(3), family_draws(3, 100, 42))
        self.assertEqual(stats, dict(mean=0., ci_lo=0., ci_hi=0.))


if __name__ == "__main__":
    unittest.main()
