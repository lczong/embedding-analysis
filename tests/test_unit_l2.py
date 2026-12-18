"""Production metric regressions on small, independently checkable inputs."""
import unittest
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_samples

from embedding_analysis.data import Embedding
from embedding_analysis.experiments.performance.nearest import binary, bins, measures, nearest, transform
from embedding_analysis.experiments.probe_space import fit_space
from embedding_analysis.experiments.boundary.frozen import frozen_samples
from embedding_analysis.experiments.multilabel.control import scores_with_controls, win_probability
from embedding_analysis.experiments.multilabel.metrics import class_ba

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'workflows'))
from unit_l2 import Verified, destination
from unit_l2_tables import compare


class NearestTests(unittest.TestCase):
    def test_lexical_ties_and_space(self):
        ids = np.array(['z', 'a', 'b'])
        x = np.array([[1, 0], [3, 0], [0, 1]])
        q = np.array([[1, 0]] * 32, dtype='f')
        for mode, name in [('unit_l2', 'a'), ('raw', 'z')]:
            result, d = nearest(ids, x, transform(q, mode), mode)
            self.assertEqual(set(result), {name})
            np.testing.assert_array_equal(d, 0)

    def test_score_and_interclass_ties(self):
        p, scores = binary((np.array(['b', 'b', 'a']), np.array([0., 1., 1.])),
                           (np.array(['a', 'a', 'b']), np.array([0., 3., 1.])))
        np.testing.assert_array_equal(p, [False, True, True])
        np.testing.assert_array_equal(scores, [.5, .75, .5])

    def test_cross_bin_false_positives(self):
        result = measures(['a', 'b'], ['a', 'a'], ['a'])
        np.testing.assert_allclose(result, [1, .5, 1, 2/3, 2/3])
        self.assertTrue(np.isnan(measures(['a'], ['a'], [])).all())

    def test_bin_endpoints(self):
        groups = bins(pd.Series([1, 10, 11, 100, 101]))
        self.assertEqual([g.tolist() for g in groups.values()], [[101], [11, 100], [1, 10]])

    def test_bad_norm(self):
        for x in (np.zeros((1, 2)), np.array([[np.inf, 0.]])):
            with self.assertRaises(ValueError):
                transform(x, 'unit_l2')
            with self.assertRaises(ValueError):
                fit_space(x)


class ProbeTests(unittest.TestCase):
    def test_frozen_order_and_binary_silhouette(self):
        ref, apply = fit_space(np.array([[2, 0], [3, 1], [1, -1]]))
        data = Embedding(np.array(['a', 'b', 'c', 'd']), np.array([[1, 3], [1, 2], [0, 1], [1, 0]]))
        sampling = {name: {'ids': ['c', 'a', 'b']} for name in ('ood', 'shuffled', 'idr')}
        got = frozen_samples(ref, apply, lambda _: data, sampling, count=3, chunk_size=2)
        expected = silhouette_samples(np.vstack([apply(data.values[[2, 0, 1]]), ref]), [0]*3+[1]*3)
        self.assertEqual(got.sequence_id.tolist(), ['c', 'a', 'b'] * 3)
        np.testing.assert_allclose(got.silhouette, np.tile(expected[:3], 3), atol=1e-6)
        for invalid in (['a', 'a', 'b'], ['a', 'c'], ['a', 'b', 'x']):
            sampling['idr']['ids'] = invalid
            with self.assertRaises(ValueError):
                frozen_samples(ref, apply, lambda _: data, sampling, count=3)

    def test_train_only_modes(self):
        x = np.random.default_rng(17).normal(size=(110, 115))
        for mode, size in [('unit_l2', 115), ('pca100', 100)]:
            ref, apply = fit_space(x, mode)
            self.assertEqual(ref.shape, (110, size))
            self.assertEqual(ref.dtype, np.float32)
            np.testing.assert_allclose(ref[:3], apply(x[:3]), atol=1e-5)

    def test_arithmetic_class_centroids(self):
        x = np.array([[1, 0], [0, 1], [-1, 0]], dtype='f')
        labels = np.array(['A', 'A', 'B'])
        multi = np.array([[-.25, .25], [-1, 0]], dtype='f')
        groups = np.array(['A|B', 'A|B'])
        scores, control = scores_with_controls(x, labels, multi, groups, x, labels)
        np.testing.assert_allclose(scores, [1, 0], atol=1e-14)
        np.testing.assert_allclose(scores, class_ba(x, labels, multi, groups).ba_score)
        self.assertEqual(control.n_single_a.item(), 2)
        self.assertEqual(control.n_single_b.item(), 1)
        # Class A wins 3.5 of 4 pairs and B wins 1.5 of 2. Weight classes equally.
        self.assertEqual(control.auc_multi_above_single.item(), (.875 + .75) / 2)

    def test_half_ties_and_missing_group(self):
        self.assertEqual(win_probability([0, 1], [0, 0]), .75)
        with self.assertRaises(ValueError):
            win_probability([1], [])


class ValidationTests(unittest.TestCase):
    def test_path_escape_and_symlink(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            with patch.dict('os.environ', {'T018_VERSION': 't018_a/../../cazy'}):
                with self.assertRaises(ValueError):
                    destination(root)
            with patch.dict('os.environ', {'T018_VERSION': 't018_new'}):
                out = destination(root)
                out.parent.mkdir(parents=True)
                out.symlink_to(root)
                with self.assertRaises(ValueError):
                    destination(root)

    def test_ties_and_cancelling_rank_changes(self):
        from unit_l2_diff import changed_peers
        frame = pd.DataFrame(dict(old=[1., 2., 3.], new=[3., 2., 1.], route=list('abc')))
        self.assertEqual(changed_peers(frame, 'route')[1], 'a, c')
        frame['new'] = [1., 2., 2.]
        self.assertEqual(changed_peers(frame, 'route'), ['', 'c', 'b'])

    def test_digest_must_match(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'test'
            path.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                Verified({str(path.resolve()): 'bad'})(path)

    def test_anchor_coverage_and_tolerance(self):
        a = pd.DataFrame({'id': ['x', 'y'], 'n': [0., 1.]})
        for b in (a.iloc[:1], a.assign(n=[0., 1.+2e-12]), a.assign(n=[0., np.nan])):
            with self.assertRaises(AssertionError):
                compare(a, b, ['id'], ['n'])


if __name__ == '__main__':
    unittest.main()
