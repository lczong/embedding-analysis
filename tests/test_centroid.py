"""Family-centroid NAE: formula, candidate definition, tie rule and family bootstrap."""
import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from embedding_analysis.data import Embedding
from embedding_analysis.experiments.centroid.compute import compute_metrics
from embedding_analysis.experiments.centroid.metrics import (
    NAE, RAW, attainable_excess, family_centroids, family_scores, paired_families, summarize_families)

# Read-only cross-check against the NAE repository when it is checked out alongside.
NAE_SCORING = Path(os.environ.get('NAE_SCORING_PATH', Path(__file__).resolve().parents[2]
                                  / 'NAE/src/nae/core/scoring.py'))


class FormulaTests(unittest.TestCase):
    def test_hand_computed(self):
        # N=10, M=4, k=2: (10h - 8) / (10*2 - 8); k=5 > M: (10h - 20) / (10*4 - 20)
        score, status = attainable_excess([0, 1, 2], 2, 4, 10)
        np.testing.assert_allclose(score, [-8/12, 2/12, 1])
        self.assertEqual(status.tolist(), ['ok'] * 3)
        np.testing.assert_allclose(attainable_excess([0, 2, 4], 5, 4, 10)[0], [-1, 0, 1])

    def test_invalid_is_nan_with_reason(self):
        score, status = attainable_excess([0, 2, 1, 4], [2, 2, 5, 10], [0, 10, 1, 4], [10, 10, 4, 10])
        self.assertTrue(np.isnan(score).all())
        self.assertEqual(status.tolist(), ['no_matching_references', 'no_nonmatching_references',
                                           'insufficient_candidates', 'full_candidate_neighborhood'])

    def test_impossible_counts_raise(self):
        for counts in [(3, 2, 4, 10), (5, 6, 4, 10), (-1, 2, 4, 10), (0, 8, 4, 10), (0, 0, 4, 10), (0, 2, 11, 10)]:
            with self.assertRaises(ValueError):
                attainable_excess(*counts)

    @unittest.skipUnless(NAE_SCORING.is_file(), 'NAE repository not available')
    def test_equals_nae_repository(self):
        spec = importlib.util.spec_from_file_location('nae_scoring_reference', NAE_SCORING)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        checked = 0
        for N in [1, 2, 7, 16, 30]:
            for M in range(N + 1):
                for k in range(1, N + 2):
                    for h in range(max(0, k - (N - M)) if k <= N else 0, min(k, M) + 1):
                        expected, reason = module.nae_v2_from_counts(h, k, M, N)
                        score, status = attainable_excess(h, k, M, N)
                        self.assertEqual(str(status), reason)
                        np.testing.assert_equal(float(score), expected)
                        checked += 1
        self.assertGreater(checked, 1000)


def families(labels):
    return pd.DataFrame({'family_label': [f'f{i:03d}' for i in range(len(labels))],
                         'class_label': list(labels), 'n_sequences': 1})


class CentroidTests(unittest.TestCase):
    def test_fixed_k_against_brute_force(self):
        X = np.random.default_rng(42).normal(size=(60, 256))
        labels = np.array(['a'] * 4 + ['b'] * 56)
        ks = [1, 3, 5, 10, 15, 50]
        distance = np.linalg.norm(X[:, None] - X[None, :], axis=-1)
        np.fill_diagonal(distance, np.inf)
        order = np.argsort(distance, axis=1)
        scores = family_scores(X, families(labels), ks)
        M = np.where(labels == 'a', 3, 55)
        for k in ks:
            h = (labels[order[:, :k]] == labels[:, None]).sum(axis=1)
            block = scores[scores.k.eq(k)]
            np.testing.assert_allclose(block[RAW], h / k)
            np.testing.assert_allclose(block[NAE], (59*h - k*M) / (59*np.minimum(k, M) - k*M))

    def test_excludes_self_by_hand(self):
        scores = family_scores(np.array([[0.], [1.], [3.], [10.], [12.]]), families('XXYYX'), [1, 2])
        scores = scores.set_index(['family_label', 'k'])
        self.assertTrue((scores.n_candidates == 4).all())
        self.assertEqual(scores.class_candidates.xs(1, level='k').tolist(), [2, 2, 1, 1, 2])
        self.assertAlmostEqual(scores.loc[('f000', 2), NAE], (4*1 - 2*2) / (4*2 - 2*2))
        self.assertAlmostEqual(scores.loc[('f002', 2), NAE], (0 - 2) / (4 - 2))

    def test_coincident_centroids_use_lexical_order(self):
        scores = family_scores(np.zeros((4, 2)), families('XYXY'), [1, 2]).set_index(['family_label', 'k'])
        # nearest: 0->1,2  1->0,2  2->0,1  3->0,1
        self.assertEqual(scores.same_class.unstack().to_numpy().tolist(), [[0, 1], [0, 0], [1, 1], [0, 1]])
        with self.assertRaisesRegex(ValueError, 'lexical'):
            family_scores(np.zeros((4, 2)), families('XYXY').iloc[::-1].reset_index(drop=True), [1])

    def test_singleton_class_is_excluded_not_zero(self):
        scores = family_scores(np.arange(5.)[:, None], families('XXXXY'), [1])
        self.assertTrue(np.isnan(scores[NAE].iloc[4]))
        self.assertEqual(scores.nae_status.iloc[4], 'no_matching_references')
        summary = summarize_families(scores, 50, 42).set_index('metric')
        self.assertEqual(summary.loc[NAE, ['n_families', 'n_excluded']].tolist(), [4, 1])
        self.assertAlmostEqual(summary.loc[NAE, 'value'], scores[NAE].mean())
        self.assertEqual(summary.loc[RAW, 'n_families'], 5)

    def test_single_sequence_family_is_kept(self):
        meta = pd.DataFrame({'family_label': ['f'] * 5 + ['g'], 'class_label': ['a'] * 5 + ['b']})
        C, labels = family_centroids(np.arange(12).reshape(6, 2), meta)
        np.testing.assert_allclose(C, [[4, 5], [10, 11]])
        self.assertEqual(labels.n_sequences.tolist(), [5, 1])

    def test_fixed_k_rejects_insufficient_families(self):
        with self.assertRaises(ValueError):
            family_scores(np.zeros((5, 2)), families('aaaaa'), [5])

    def test_l2_normalizes_sequences_before_averaging(self):
        X = np.zeros((6, 256))
        X[:, :2] = [[3, 0], [0, 4], [0, 2], [0, 6], [1, 0], [2, 0]]
        meta = pd.DataFrame({'sequence_id': list('123456'),
                             'family_label': ['f', 'f', 'g', 'g', 'h', 'h'],
                             'class_label': ['a', 'a', 'b', 'b', 'a', 'a']})
        cfg = {'experiments': {'centroid': {'ks': [1], 'bootstrap': {'n_resamples': 20}}},
               'routes': {'route': {'dimensions': 256, 'datasets': {'train': {}}}}}
        with tempfile.TemporaryDirectory() as directory, \
             patch('embedding_analysis.experiments.centroid.compute.load_embedding', return_value=Embedding(meta.sequence_id.to_numpy(), X)), \
             patch('embedding_analysis.experiments.centroid.compute.read_metadata', return_value=meta):
            compute_metrics(cfg, 'route', Path(directory))
            centroids = pd.read_csv(Path(directory) / 'centroids.csv')
            np.testing.assert_allclose(centroids[['E1', 'E2']], [[.5, .5], [0, 1], [1, 0]])
            self.assertIn(NAE, pd.read_csv(Path(directory) / 'metrics.csv').metric.tolist())

    def scores(self, values):
        return pd.DataFrame([{'family_label': f, 'k': k, NAE: v, RAW: (v + 1) / 2}
                             for k, vs in values.items() for f, v in zip('abc', vs)])

    def test_bootstrap_matches_explicit_resampling(self):
        values = {1: [0., 1., 1.], 3: [-.2, .4, .8]}
        result = summarize_families(self.scores(values), 250, 17)
        draws = np.random.default_rng(17).integers(0, 3, size=(250, 3))
        for k, v in values.items():
            row = result[result.metric.eq(NAE) & result.k.eq(k)].iloc[0]
            np.testing.assert_allclose([row.ci_low, row.ci_high], np.quantile(np.array(v)[draws].mean(1), [.025, .975]))
        with self.assertRaises(ValueError):
            summarize_families(self.scores(values), 1)

    def test_paired_effects_within_family(self):
        a, b = self.scores({1: [.1, .2, .9]}), self.scores({1: [.3, .2, .5]})
        row = paired_families({'direct': a, 'l1c': b}, 400, 42).iloc[0]
        delta = np.array([.2, 0, -.4])
        draws = np.random.default_rng(42).integers(3, size=(400, 3))
        np.testing.assert_allclose([row['mean'], row.ci_lo, row.ci_hi],
                                   [delta.mean(), *np.quantile(delta[draws].mean(1), [.025, .975])])
        self.assertEqual((row.route, row.baseline, row.n_improved, row.n_worse, row.n_equal), ('l1c', 'direct', 1, 1, 1))
        with self.assertRaisesRegex(ValueError, 'not paired'):
            paired_families({'direct': a, 'l1c': b.iloc[1:]}, 10, 42)


if __name__ == '__main__':
    unittest.main()
