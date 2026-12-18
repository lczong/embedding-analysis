"""Synthetic checks for T022 rendering and delivery, independent of GPFS assets."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_hex
import numpy as np
import pandas as pd

from embedding_analysis.experiments.fig6_final.audit import TAG, ZIP, clean, targets
from embedding_analysis.experiments.fig6_final.inputs import (
    MAIN, SUPP, bridge, check_gate, check_rejection, percent_curve, point_hash,
)
from embedding_analysis.experiments.fig6_final.layout import label_points
from embedding_analysis.experiments.fig6_final.local import bounds, colors, contours
from embedding_analysis.experiments.fig6_final.plots import endpoints


class FrozenDataTests(unittest.TestCase):
    def test_gate_exact_and_tails(self):
        table = pd.DataFrame(dict(threshold=[1., .9, -1., .9], survival=[0., .42, 1., .12],
                                  role="held_out", weighting=["family"]*3 + ["protein"]))
        curve = percent_curve(table, "held_out")
        np.testing.assert_array_equal(curve[0], [0, 95, 100])
        self.assertEqual(check_gate(curve, .42), (42., 0.))
        with self.assertRaises(ValueError):
            check_gate(curve, .42 + 2e-14)
        with self.assertRaises(ValueError):
            check_gate((np.array([94.99, 95.01]), np.array([42., 42.])), .42)

    def test_threshold_is_strict(self):
        d = pd.DataFrame(dict(k=10, distance=[.5, .8, .81], rejected=[False, False, True]))
        np.testing.assert_allclose(check_rejection(d, .8), [.625, 1., 1.0125])
        d.loc[1, "rejected"] = True
        with self.assertRaises(ValueError):
            check_rejection(d, .8)

    def test_bridge_sign_and_whitelist(self):
        raw = pd.DataFrame(dict(kind=["held_out", "known_evaluation", "non_target", "core", "shuffled"],
                                truth=list("abcde"), n=5, E_ext=1., I_knn=[-.9, -1.2, -1, -1, -1], R95_frac=.2))
        data = bridge(raw)
        self.assertEqual(list(data.truth), ["a", "b"])
        self.assertEqual(list(data.y < data.x), [True, False])

    def test_coordinates_follow_ids(self):
        df = pd.DataFrame(dict(sequence_id=["a", "b"], x=[.4, -1.], y=[0., 1.]))
        self.assertEqual(point_hash(df), point_hash(df.iloc[::-1]))
        self.assertNotEqual(point_hash(df), point_hash(df.assign(sequence_id=["b", "a"])))
        self.assertNotEqual(point_hash(df), point_hash(df.assign(x=[np.nextafter(.4, 1.), -1.])))
        with self.assertRaises(ValueError):
            point_hash(df.assign(sequence_id=["a", "a"]))


class ArtworkTests(unittest.TestCase):
    def test_discontinuity_and_saturation(self):
        x = [0, .5, .75, 1, np.nextafter(1., 2.), 1.25, 1.5, 2.]
        self.assertEqual(list(map(to_hex, colors(x))), [
            "#fafaf9", "#fafaf9", "#d6d3d1", "#9a938c", "#8b7cf6", "#5b3cc4", "#2a105c", "#2a105c"])

    def test_shared_square_and_indicator_clearance(self):
        left = pd.DataFrame(dict(x=[-10, 1], y=[-2, 4]))
        right = pd.DataFrame(dict(x=[3, 10], y=[-1, 0]))
        limits = bounds([left, right])
        dx, dy = np.diff(limits).ravel()
        self.assertAlmostEqual(dx, dy)
        for frame in [left, right]:
            xy = (frame.to_numpy()-limits[:, 0])/dx
            self.assertTrue((xy > .075).all() and (xy < .96).all())

    def test_sparse_contour_expands_without_clipping(self):
        xy = np.random.default_rng(11).normal(size=(11, 2))
        curves = contours(xy)
        self.assertTrue(curves)
        for curve in curves:
            np.testing.assert_allclose(curve[0], curve[-1])
        self.assertEqual(contours(xy[:4]), [])

    def test_both_ends_in_bounds(self):
        a, b = np.array([-.5, 1.5]), np.array([-.3, .95])
        for left, right in [(a, b), (b, a)]:
            lo, hi = endpoints(left, right, 0, 1)
            self.assertLess(lo, -.5)
            self.assertGreater(hi, 1.5)

    def test_crowded_labels_keep_anchors(self):
        fig, ax = plt.subplots()
        try:
            points = np.array([[.5, .5], [.501, .499], [.499, .5]])
            labels = [(name, xy, "black", False) for name, xy in zip(["A", "B", "C"], points)]
            texts = label_points(ax, labels, points, points)
            self.assertEqual(len(texts), 3)
            self.assertEqual(len({t.get_position() for t in texts}), 3)
        finally:
            plt.close(fig)

    def test_selection_and_terms(self):
        self.assertEqual(MAIN, ("GH6", "AA2", "C111", "A32"))
        self.assertEqual(set(SUPP), {"S78", "GH4", "GH141", "PL10", "M09", "C18"})
        clean("NAE 0.93 · R95 99.1% · y 0.84")
        for text in ["NIE", "2U−1", "2 U - 1"]:
            with self.assertRaises(ValueError):
                clean(text)

    def test_new_targets_only(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp).resolve()
            d, z, side = targets(out)
            self.assertEqual(d, out/"_versions"/TAG)
            self.assertEqual(z.name, ZIP)
            for path in (d, z, side):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
                with self.assertRaises(ValueError):
                    targets(out)
                path.unlink()
            d.symlink_to(out)
            with self.assertRaises(ValueError):
                targets(out)
