import unittest

import numpy as np
import pandas as pd

from embedding_analysis.experiments.held_out.rejection import evaluate_threshold, primary_scores


class RejectionCacheTests(unittest.TestCase):
    def test_primary_k_overrides_legacy_score_without_mutating_cache(self):
        saved = pd.DataFrame({"score": [9., 10.], "score_k3": [1., 2.], "score_k10": [9., 10.]})
        np.testing.assert_array_equal(primary_scores(saved, 3).score, [1., 2.])
        np.testing.assert_array_equal(primary_scores(saved, 10).score, [9., 10.])
        np.testing.assert_array_equal(saved.score, [9., 10.])
        with self.assertRaisesRegex(ValueError, "score_k5"):
            primary_scores(saved, 5)

    def test_main_and_sensitivity_share_threshold_and_family_rates(self):
        cal = pd.DataFrame({"score_k3": [1., 2., 2.]})
        held = pd.DataFrame(dict(sequence_id=["a", "b", "c"], cazy_class=["GH"] * 3,
                                 cazy_family=["GH6", "GH6", "GH9"], score_k3=[2., 3., 3.]))
        family, point = evaluate_threshold(cal, cal, held, .95, "higher", "score_k3")
        main_family, main_point = evaluate_threshold(
            primary_scores(cal, 3), primary_scores(cal, 3), primary_scores(held, 3), .95, "higher")
        pd.testing.assert_frame_equal(family, main_family)
        self.assertEqual(point, main_point)
        self.assertEqual(point["threshold"], 2.)
        self.assertEqual(point["rejection_macro"], .75)
        self.assertAlmostEqual(point["rejection_micro"], 2 / 3)
