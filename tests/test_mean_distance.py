import unittest

import numpy as np
import pandas as pd

from embedding_analysis.experiments.held_out.neighbors import aggregate_distances
from embedding_analysis.experiments.held_out.survival import survival


class MeanDistance(unittest.TestCase):
    def test_default_and_mean(self):
        d = np.array([[.1, .2, .7]], dtype=np.float32)
        np.testing.assert_array_equal(aggregate_distances(d, 2), d[:, 1])
        np.testing.assert_array_equal(aggregate_distances(d, 2, "mean"),
                                      d[:, :2].astype(float).mean(axis=1))
        np.testing.assert_array_equal(aggregate_distances(d, 1, "mean"), d[:, 0])

    def test_invalid(self):
        for k, mode in [(0, "mean"), (3, "mean"), (1, "median")]:
            with self.assertRaises(ValueError):
                aggregate_distances(np.ones((2, 2)), k, mode)

    def test_survival_inclusive_ties_and_area(self):
        data = pd.DataFrame(dict(NIE=[-1., .9, .9, 1.], cazy_family=list("AABB")))
        result = survival(data, True)
        self.assertEqual(result.loc[result.threshold == .9, "survival"].item(), .75)
        self.assertAlmostEqual(np.diff(result.threshold) @ result.survival.values[1:] / 2,
                               (1 + data.NIE.mean()) / 2)

    def test_weights(self):
        data = pd.DataFrame(dict(NIE=[-1., -1., 1.], cazy_family=list("AAB")))
        for family, expected in [(True, .5), (False, 1/3)]:
            result = survival(data, family)
            self.assertAlmostEqual(result.survival.iloc[-1], expected)
