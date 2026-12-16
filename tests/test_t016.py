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


class ProbeAudit(unittest.TestCase):
    def test_cosine(self):
        from t016_probes import cosine_silhouette
        from embedding_analysis.experiments.boundary.metrics import target_silhouette
        rng = np.random.default_rng(42)
        x, y = (unit(rng.normal(size=(n, 8))) for n in [12, 29])
        np.testing.assert_allclose(cosine_silhouette(x, y), target_silhouette(x, y, 'cosine'), atol=1e-14)

    def test_ties_and_symmetry(self):
        from t016_probes import probability
        self.assertEqual(probability(np.array([1, 1]), np.array([0, 1, 2])), .5)

    def test_centroid_and_midpoint(self):
        from t016_probes import bas
        np.testing.assert_allclose(bas(np.array([[0.], [1.], [2.]]), np.array([[0.], [2.]])), [0, 1, 0])

    def test_control_equal_weights(self):
        from t016_probes import score_bas
        y = np.array(['A','B'])
        x = np.array([[0.], [2.]])
        t = np.array([[1.], [1.], [0.]])
        scores, ctrl = score_bas(x, y, np.array([[.5]]), np.array(['A|B']), t, np.array(['A','A','B']))
        self.assertEqual(ctrl.auc_multi_above_single.iloc[0], .5)
        self.assertEqual(scores[0], .5)

    def test_singleton_correlation(self):
        from t016_summary import correlate
        self.assertTrue(np.isnan(correlate(np.ones(1), np.zeros(1))['pearson']))

    def test_paper_comparison(self):
        import tempfile
        from pathlib import Path
        from t016_check_paper import compare
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            saved = root/'scores/cazy/esm2__l0-ft-ce'
            paper = root/'cazy/boundary/tables/esm2__l0-ft-ce'
            saved.mkdir(parents=True)
            paper.mkdir(parents=True)
            import pandas as pd
            pd.DataFrame(dict(group=['ood'], sequence_id=['A'], pca=[.5])).to_csv(
                saved/'boundary.csv.gz', index=False)
            for identifier, value, status in [('A',.5,'pass'), ('B',.5,'id_mismatch'), ('A',.4,'score_mismatch')]:
                (paper/'silhouette_samples.csv').write_text(
                    f'dataset_role,sequence_id,silhouette\nood,{identifier},{value}\n')
                results = compare(root, root)
                self.assertEqual(results[0]['status'], status)
                self.assertEqual(results[1]['status'], 'missing')
