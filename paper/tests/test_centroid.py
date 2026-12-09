"""Centroid summaries contain both k-dependent and scalar metrics."""
import unittest
import pandas as pd

from embedding_analysis.publication.figures import selected_centroid_nae


class CentroidSelectionTests(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame([
            ('a', 'family_centroid_nae', 1, .7),
            ('a', 'family_centroid_nae', 3, .6),
            ('b', 'family_centroid_nae', 1, .9),
            ('b', 'family_centroid_nae', 3, .8),
            ('a', 'class_silhouette', float('nan'), -.1),
        ], columns=['route', 'metric', 'k', 'value'])
        self.selection = {'routes': ['b', 'a']}

    def test_scalar_metrics_excluded_and_order_preserved(self):
        result = selected_centroid_nae(self.data, self.selection)
        self.assertEqual(result.route.tolist(), ['b', 'b', 'a', 'a'])
        self.assertEqual(len(result), 4)

    def test_missing_route_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Missing'):
            selected_centroid_nae(self.data, {'routes': ['absent']})

    def test_inconsistent_k_rejected(self):
        with self.assertRaisesRegex(ValueError, 'same k'):
            selected_centroid_nae(self.data.drop(index=3), self.selection)

    def test_duplicate_k_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            selected_centroid_nae(pd.concat([self.data, self.data.iloc[:1]]), self.selection)

    def test_invalid_nae_rejected(self):
        self.data.loc[0, 'value'] = 1.1
        with self.assertRaisesRegex(ValueError, 'Invalid'):
            selected_centroid_nae(self.data, self.selection)

    def test_panel_ci_style_overrides_upstream(self):
        import matplotlib.pyplot as plt
        from matplotlib.collections import PolyCollection
        from embedding_analysis.publication.figures import build_figure
        self.data['ci_low'] = self.data.value - .05
        self.data['ci_high'] = self.data.value + .05
        spec = {'kind': 'centroid_nae', 'source': {'stage': 'tables'}, 'selection': self.selection}
        style = {'size_inches': [6.4, 4.6], 'axes_rect': [.13, .16, .84, .81], 'ci_style': 'shaded', 'ylim': [0, 1.02]}
        cfg = {'plot': {'centroid': {'ci_style': 'errorbar'}}}
        fig, ax, _, details = build_figure(self.data, cfg, spec, style)
        try:
            self.assertEqual(details['ci_style'], 'shaded')
            self.assertEqual(list(ax.get_ylim()), [0, 1.02])
            self.assertEqual(len(ax.get_yticks()), 6)
            self.assertEqual(sum(isinstance(c, PolyCollection) for c in ax.collections), 2)
        finally:
            plt.close(fig)
        with self.assertRaisesRegex(ValueError, 'hides values'):
            build_figure(self.data.assign(value=-.2), cfg, spec, style)
        with self.assertRaisesRegex(ValueError, 'complete bootstrap'):
            build_figure(self.data.drop(columns=['ci_low', 'ci_high']), cfg, spec, style)
