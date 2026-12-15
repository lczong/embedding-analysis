"""Run with PYTHONPATH=src:workflows python -m unittest discover -s tests -p test_t016.py."""
import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "workflows"))
from t016_centroids import check, unit
from t016_nn import measures, reference, search


class DistanceAudit(unittest.TestCase):
    def test_centroids_preserve_direction(self):
        centers = np.array([[3., 4.], [0., 2.]])
        np.testing.assert_allclose(unit(centers), [[.6, .8], [0., 1.]])
        with self.assertRaises(ValueError):
            unit(np.zeros((1, 2)))

    def test_absolute_anchor(self):
        check([1.], [1. + 1e-15])
        with self.assertRaises(AssertionError):
            check([1.], [1. + 1e-11])

    def test_lexical_tie(self):
        ids = np.array(['z', 'a', 'b'])
        x = np.array([[0, 1], [1, 0], [0, -1]], dtype=np.float32)
        names, distances = search(ids, x, np.zeros((32, 2), dtype=np.float32))
        self.assertTrue((names == 'a').all())
        np.testing.assert_array_equal(distances, np.ones(32))

    def test_cross_bin_false_positive(self):
        metrics = measures(['A', 'B'], ['A', 'A'], ['A'])
        self.assertAlmostEqual(metrics['macro_f1'], 2/3)
        self.assertEqual(metrics['accuracy'], 1)

    def test_empty_tail(self):
        report = '## L2 family\n| tail | 0 | 0 | m | N/A | N/A |'
        self.assertTrue(np.isnan(reference(report, 'L2', 'm', 'tail')).all())
