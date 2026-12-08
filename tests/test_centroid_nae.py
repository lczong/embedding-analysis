"""Centroid NAE: formula, candidate definitions, tie rule and paired family statistics."""
import importlib.util
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from embedding_analysis.experiments.centroid.metrics import centroid_metrics
from embedding_analysis.experiments.centroid_nae.compute import load_normalized
from embedding_analysis.experiments.centroid_nae.metrics import (
    attainable_excess, class_breakdown, held_out_scores, held_out_per_family,
    paired_effects, summarize, train_scores)
from embedding_analysis.experiments.centroid_nae.combine import direction_changes, verdict
from embedding_analysis.experiments.held_out.data import normalized_embeddings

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


class ScoreTests(unittest.TestCase):
    def test_train_excludes_self_and_counts(self):
        centers = np.array([[0.], [1.], [3.], [10.], [12.]])
        known = pd.DataFrame(dict(family=list('abcde'), family_class=list('XXYYX'), n_train=[1] * 5))
        frame = train_scores(centers, known, [1, 2]).set_index(['family', 'neighborhood_size'])
        self.assertTrue((frame.n_candidates == 4).all())
        self.assertEqual(frame.class_candidates.xs(1, level=1).tolist(), [2, 2, 1, 1, 2])
        # a: b, c -> 1, 1; e: d, c -> 0, 0; c: b, a -> 0, 0
        self.assertEqual(frame.loc[[('a', 1), ('a', 2), ('e', 2), ('c', 2)], 'same_class'].tolist(), [1, 1, 0, 0])
        self.assertAlmostEqual(frame.loc[('a', 2), 'nae'], (4*1 - 2*2) / (4*2 - 2*2))
        self.assertAlmostEqual(frame.loc[('c', 2), 'nae'], (0 - 2) / (4 - 2))
        self.assertAlmostEqual(frame.loc[('c', 2), 'raw_ceiling'], .5)

    def test_singleton_class_excluded_not_zero(self):
        centers = np.arange(5.)[:, None]
        known = pd.DataFrame(dict(family=list('abcde'), family_class=list('XXXXY'), n_train=[1] * 5))
        frame = train_scores(centers, known, [1])
        row = frame.set_index('family').loc['e']
        self.assertEqual(row.nae_status, 'no_matching_references')
        self.assertTrue(np.isnan(row.nae))
        summary = summarize(frame.assign(space='s'), ['s'], 50, 42).set_index('metric')
        self.assertEqual((summary.loc['nae', 'n_families'], summary.loc['nae', 'n_excluded']), (4, 1))
        self.assertAlmostEqual(summary.loc['nae', 'mean'], frame.nae.mean())
        self.assertEqual(summary.loc['raw', 'n_families'], 5)

    def test_coincident_centroids_use_lexical_order(self):
        known = pd.DataFrame(dict(family=list('abcd'), family_class=list('XYXY'), n_train=[1] * 4))
        frame = train_scores(np.zeros((4, 2)), known, [1, 2]).set_index(['family', 'neighborhood_size'])
        # nearest: a->b,c  b->a,c  c->a,b  d->a,b
        self.assertEqual(frame.same_class.unstack().to_numpy().tolist(), [[0, 1], [0, 0], [1, 1], [0, 1]])
        with self.assertRaisesRegex(ValueError, 'lexical'):
            train_scores(np.zeros((4, 2)), known.iloc[::-1].reset_index(drop=True), [1])

    def test_purity_matches_published_implementation(self):
        rng = np.random.default_rng(1)
        centers = rng.normal(size=(40, 8))
        known = pd.DataFrame(dict(family=[f'f{i:02d}' for i in range(40)],
                                  family_class=rng.choice(list('ABC'), 40), n_train=1))
        ours = train_scores(centers, known, [1, 3, 10])
        theirs = centroid_metrics(centers, known.family_class.to_numpy(), [1, 3, 10])
        for k in [1, 3, 10]:
            self.assertAlmostEqual(ours[ours.neighborhood_size.eq(k)].raw.mean(),
                                   theirs.loc[theirs.k.eq(k), 'value'].iloc[0])

    def test_held_out_uses_all_centroids_and_averages_in_family(self):
        centers = np.array([[0.], [1.], [5.], [6.]])
        known = pd.DataFrame(dict(family=list('abcd'), family_class=list('XXYY'), n_train=[1] * 4))
        held = pd.DataFrame(dict(sequence_id=['q1', 'q2', 'q3'], family_class=list('XXY'), family=['n', 'n', 'm']))
        scores = held_out_scores(np.array([[0.], [5.4], [0.2]]), held, centers, known, [2])
        self.assertTrue((scores.n_candidates == 4).all() and (scores.class_candidates == 2).all())
        self.assertEqual(scores.nae.tolist(), [1, -1, -1])
        family = held_out_per_family(scores).set_index('family')
        self.assertEqual(family.loc['n', ['n_proteins', 'raw', 'nae']].tolist(), [2, .5, 0])
        with self.assertRaisesRegex(ValueError, 'occurs in train'):
            held_out_scores(np.zeros((3, 1)), held.assign(family='a'), centers, known, [2])


class LoaderTests(unittest.TestCase):
    def test_aligned_and_identical_to_held_out_loader(self):
        x = np.random.default_rng(0).normal(size=(7, 5))
        meta = pd.DataFrame(dict(sequence_id=list('abcdefg')))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'x.csv'
            order = [3, 1, 6, 0, 2, 5, 4]
            pd.DataFrame(x[order], index=meta.sequence_id[order]).to_csv(path, header=False)
            ours, deviation = load_normalized(path, meta.sequence_id, 5, chunk_size=3)
            theirs, _ = normalized_embeddings(path, meta, 5, Path(directory) / 'c.npy', 'h', chunk_size=3)
            np.testing.assert_array_equal(ours, np.array(theirs))
            np.testing.assert_allclose(ours, x / np.linalg.norm(x, axis=1, keepdims=True), atol=1e-6)
            self.assertLess(deviation, 1e-6)
            for ids in [list('abcdefgh'), list('abcdef')]:
                with self.assertRaises(ValueError):
                    load_normalized(path, ids, 5)


class StatisticsTests(unittest.TestCase):
    def frame(self):
        rows = []
        for space, values in dict(direct=[.1, .2, .9, .4], l1c=[.3, .2, .5, 1.]).items():
            for k, shift in [(1, 0), (3, .05)]:
                rows += [dict(space=space, family=f, family_class='X' if i < 2 else 'Y', neighborhood_size=k,
                              raw=v + shift, nae=2*v - 1) for i, (f, v) in enumerate(zip('abcd', values))]
        return pd.DataFrame(rows)

    def test_paired_bootstrap_explicit_and_shared_draws(self):
        frame = self.frame()
        picks = np.random.default_rng(42).integers(4, size=(500, 4))
        effect = paired_effects(frame, [('l1c', 'direct')], 500, 42).set_index(['neighborhood_size', 'metric'])
        delta = np.array([.2, 0, -.4, .6])
        np.testing.assert_allclose(effect.loc[(1, 'raw'), ['mean', 'ci_lo', 'ci_hi']].astype(float),
                                   [delta.mean(), *np.quantile(delta[picks].mean(1), [.025, .975])])
        # Same draws: an affine metric has an exactly affine interval.
        np.testing.assert_allclose(effect.loc[(1, 'nae'), ['mean', 'ci_lo', 'ci_hi']].astype(float),
                                   2 * effect.loc[(1, 'raw'), ['mean', 'ci_lo', 'ci_hi']].astype(float))
        np.testing.assert_allclose(effect.loc[(1, 'raw'), 'ci_lo'], effect.loc[(3, 'raw'), 'ci_lo'])
        self.assertEqual(effect.loc[(1, 'raw'), ['n_up', 'n_down', 'n_tie']].tolist(), [2, 1, 1])

    def test_missing_family_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            paired_effects(self.frame().iloc[1:], [('l1c', 'direct')], 10, 42)

    def test_class_breakdown_is_unweighted_family_mean(self):
        frame = self.frame().assign(class_candidates=5, n_candidates=20, raw_ceiling=1.)
        table = class_breakdown(frame, 'l1c', 'direct').set_index(['neighborhood_size', 'family_class'])
        self.assertAlmostEqual(table.loc[(1, 'X'), 'raw_delta'], .1)
        self.assertAlmostEqual(table.loc[(1, 'Y'), 'nae_delta'], .2)
        self.assertAlmostEqual(table.loc[(3, 'X'), 'nae_per_raw'], 3*20 / (20*3 - 3*5))

    def test_direction_changes(self):
        result = direction_changes(pd.Series([.1, -.1, 0, .1], list('abcd')), pd.Series([-.2, -.1, .3, 1e-15], list('abcd')))
        self.assertEqual(result, dict(opposite=['a'], tie_in_one=['c', 'd']))

    def test_verdict_rule(self):
        make = lambda *v: dict(mean=v[0], ci_lo=v[1], ci_hi=v[2])
        self.assertEqual(verdict([make(.1, .01, .2), make(.3, .2, .4)]), 'supported')
        self.assertEqual(verdict([make(.1, -.01, .2), make(.3, .2, .4)]), 'not supported')
        self.assertEqual(verdict([make(.1, .01, .2), make(-.3, -.4, -.2)]), 'not supported')
        self.assertEqual(verdict([make(-.1, -.2, -.01), make(-.3, -.4, -.2)]), 'supported in the opposite direction')


if __name__ == '__main__':
    unittest.main()
