"""Label-free class consensus: counts, class NAE, tie rules, metrics and bins."""
import unittest

import numpy as np
import pandas as pd

from embedding_analysis.experiments.held_out import consensus as cs
from embedding_analysis.experiments.centroid.metrics import attainable_excess


class ConsensusTests(unittest.TestCase):
    classes = ["AA", "GH", "GT"]

    def test_counts_reject_unknown_and_sum_to_k(self):
        counts = cs.class_counts([["GH", "GH", "AA"], ["GT", "AA", "AA"]], self.classes)
        np.testing.assert_array_equal(counts, [[1, 2, 0], [2, 0, 1]])
        with self.assertRaises(ValueError):
            cs.class_counts([["GH", "XX", "AA"]], self.classes)

    def test_class_nae_matches_true_class_formula(self):
        counts = np.array([[2, 4, 4], [0, 10, 0]])
        sizes, n = np.array([36, 400, 564]), 1000
        nae = cs.class_nae(counts, 10, sizes, n)
        for i in range(2):
            for j in range(3):
                expected = attainable_excess(counts[i, j], 10, sizes[j], n)[0]
                self.assertAlmostEqual(nae[i, j], float(expected), places=14)
        # discussion example: a rare class with 2/10 beats a large class with 4/10
        self.assertGreater(nae[0, 0], nae[0, 1])
        self.assertAlmostEqual(nae[1, 1], 1.)
        with self.assertRaises(ValueError):
            cs.class_nae([[1, 2, 3]], 10, sizes, n)

    def test_rare_class_saturates_when_class_is_smaller_than_k(self):
        # 6 candidate families of class G, M=10: 6/10 neighbours reach the attainable maximum
        nae = cs.class_nae([[6, 4]], 10, [6, 253], 259)
        self.assertAlmostEqual(nae[0, 0], 1.)

    def test_predictions_and_tie_rules(self):
        counts = np.array([[2, 4, 4],   # GH/GT tie on count -> higher NAE (GH, smaller class)
                           [2, 4, 4],
                           [5, 5, 0]])  # AA/GH count tie and B1 tie handled below
        nae = np.array([[.17, .05, .02],
                        [.17, .02, .02],  # GH/GT tie on count and NAE -> lexical GH
                        [.5, .5, -.1]])   # B1 tie on NAE -> count tie -> lexical AA
        out = cs.predict(counts, nae, self.classes, 10)
        self.assertEqual(out.pred_majority.tolist(), ["GH", "GH", "AA"])
        self.assertEqual(out.pred_b1.tolist(), ["AA", "AA", "AA"])
        np.testing.assert_allclose(out.p_max, [.4, .4, .5])
        np.testing.assert_allclose(out.nae_star, [.17, .17, .5])
        np.testing.assert_allclose(out.nae_b1_margin, [.12, .15, 0.])
        np.testing.assert_allclose(out.nae_majority, [.05, .02, .5])
        np.testing.assert_allclose(out.nae_majority_margin, [-.12, -.15, 0.])

    def test_weighted_classification_and_macro_f1(self):
        true = np.array(["A", "A", "A", "B"])
        pred = np.array(["A", "A", "B", "B"])
        summary, per_class = cs.classification(true, pred)
        self.assertAlmostEqual(summary["accuracy"], .75)
        f1_a, f1_b = 2*2/(3+2), 2*1/(1+2)
        self.assertAlmostEqual(summary["macro_f1"], (f1_a + f1_b) / 2)
        weighted, _ = cs.classification(true, pred, weights=[1/3, 1/3, 1/3, 1.])
        self.assertAlmostEqual(weighted["accuracy"], (2/3 + 1) / 2)
        # predicted-only classes do not enter the macro average
        summary, per_class = cs.classification(np.array(["A", "A"]), np.array(["A", "C"]), labels=["A", "C"])
        self.assertAlmostEqual(summary["macro_f1"], 2*1/(2+1))
        self.assertTrue(np.isnan(per_class.set_index("cls").loc["C", "recall"]))

    def test_family_weights_sum_to_one_per_family(self):
        w = cs.family_weights(["F1", "F1", "F2"])
        np.testing.assert_allclose(w, [.5, .5, 1.])

    def test_auroc_matches_pairwise_definition_with_ties_and_weights(self):
        rng = np.random.default_rng(0)
        score = rng.integers(0, 5, 60).astype(float)
        positive = rng.random(60) > .4
        weights = rng.random(60) + .1
        pos, neg = np.where(positive)[0], np.where(~positive)[0]
        pair = sum(weights[i]*weights[j]*((score[i] > score[j]) + .5*(score[i] == score[j]))
                   for i in pos for j in neg) / (weights[pos].sum()*weights[neg].sum())
        self.assertAlmostEqual(cs.auroc(score, positive, weights), pair, places=12)
        self.assertTrue(np.isnan(cs.auroc([1, 2], [True, True])))

    def test_score_bins(self):
        bins = cs.score_bins([-.4, .3, .49, .5, .7, .9, .999, 1.])
        self.assertEqual(bins.tolist(), ["<0.3", "0.3-0.5", "0.3-0.5", "0.5-0.7", "0.7-0.9",
                                         "0.9-<1.0", "0.9-<1.0", "=1.0"])
        with self.assertRaises(ValueError):
            cs.score_bins([1.1])


if __name__ == "__main__":
    unittest.main()
