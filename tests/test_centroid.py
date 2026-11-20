"""Checks for centroid experiment variants."""
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
from embedding_analysis.data import Embedding
from embedding_analysis.experiments.centroid.compute import compute_metrics
import numpy as np
from embedding_analysis.experiments.centroid.metrics import centroid_metrics, family_centroids, bootstrap_purity
import pandas as pd


class CentroidTests(unittest.TestCase):
    def test_fixed_k_against_brute_force(self):
        X = np.random.default_rng(42).normal(size=(60, 256))
        labels = np.array(['a'] * 4 + ['b'] * 56)
        ks = [1, 3, 5, 10, 15, 50]
        distance = np.linalg.norm(X[:, None] - X[None, :], axis=-1)
        np.fill_diagonal(distance, np.inf)
        order = np.argsort(distance, axis=1)
        result, details = centroid_metrics(X, labels, ks, return_details=True)
        for k in ks:
            expected = (labels[order[:, :k]] == labels[:, None]).mean()
            actual = result.loc[(result.metric == 'knn_class_purity') & (result.k == k), 'value'].iloc[0]
            self.assertAlmostEqual(actual, expected)
        self.assertTrue((details.effective_k == details.k).all())

    def test_single_sequence_family_is_kept(self):
        meta = pd.DataFrame({'family_label': ['f'] * 5 + ['g'], 'class_label': ['a'] * 5 + ['b']})
        C, labels = family_centroids(np.arange(12).reshape(6, 2), meta)
        np.testing.assert_allclose(C, [[4, 5], [10, 11]])
        result, detail = centroid_metrics(C, labels.class_label, [1], return_details=True)
        self.assertTrue((detail.purity == 0).all())

    def test_fixed_k_rejects_insufficient_families(self):
        with self.assertRaises(ValueError):
            centroid_metrics(np.zeros((5, 2)), ['a'] * 5, [5])

    def test_l2_normalizes_sequences_before_averaging(self):
        X = np.zeros((4, 256))
        X[:, :2] = [[3, 0], [0, 4], [0, 2], [0, 6]]
        meta = pd.DataFrame({'sequence_id': list('1234'),
                             'family_label': ['f', 'f', 'g', 'g'],
                             'class_label': ['a', 'a', 'b', 'b']})
        cfg = {'experiments': {'centroid': {'ks': [1]}},
               'routes': {'route': {'dimensions': 256, 'datasets': {'train': {}}}}}
        with tempfile.TemporaryDirectory() as directory, \
             patch('embedding_analysis.experiments.centroid.compute.load_embedding', return_value=Embedding(meta.sequence_id.to_numpy(), X)), \
             patch('embedding_analysis.experiments.centroid.compute.read_metadata', return_value=meta):
            compute_metrics(cfg, 'route', Path(directory))
            centroids = pd.read_csv(Path(directory) / 'centroids.csv')
            np.testing.assert_allclose(centroids[['E1', 'E2']], [[.5, .5], [0, 1]])

    def test_coincident_centroids_exclude_self(self):
        _, details = centroid_metrics(np.zeros((3, 2)), np.array(['a', 'b', 'c']), [1, 2], return_details=True)
        self.assertTrue((details.purity == 0).all())

    def test_bootstrap_matches_explicit_resampling(self):
        details = pd.DataFrame({'family_index': [0, 1, 2, 0, 1, 2],
                                'k': [1, 1, 1, 3, 3, 3],
                                'purity': [0., 1., 1., .2, .4, .8]})
        result = bootstrap_purity(details, 250, 17)
        draws = np.random.default_rng(17).integers(0, 3, size=(250, 3))
        values = np.array([[0., .2], [1., .4], [1., .8]])
        expected = np.quantile(values[draws].mean(axis=1), [.025, .975], axis=0)
        np.testing.assert_allclose(result[['ci_low', 'ci_high']].to_numpy(), expected.T)
        pd.testing.assert_frame_equal(result, bootstrap_purity(details, 250, 17))

    def test_constant_bootstrap_has_zero_width(self):
        details = pd.DataFrame({'family_index': [0, 1, 2], 'k': [1, 1, 1], 'purity': [.5] * 3})
        result = bootstrap_purity(details, 200, 42)
        self.assertEqual(result.ci_low.iloc[0], .5)
        self.assertEqual(result.ci_high.iloc[0], .5)
        with self.assertRaises(ValueError):
            bootstrap_purity(details, 1)
