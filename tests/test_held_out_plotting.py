import unittest

import matplotlib.pyplot as plt

from embedding_analysis.experiments.held_out.local_style import family_label_colors
from embedding_analysis.experiments.held_out.plot_common import validate_canvas


class PlotValidationTests(unittest.TestCase):
    def test_clipped_figure_text_is_rejected_before_export(self):
        fig = plt.figure(figsize=(2, 2))
        try:
            fig.text(1.1, .5, "outside")
            with self.assertRaisesRegex(ValueError, "Clipped"):
                validate_canvas(fig)
        finally:
            plt.close(fig)

    def test_label_class_comes_from_metadata_not_family_name_prefix(self):
        colors = family_label_colors({'query': 'GH', 'neighbor': 'GH', 'GHnamed': 'GT'},
                                     'query', {'GH': '#A64B00', 'GT': '#70178B'})
        self.assertEqual(colors['query'], '#A64B00')
        self.assertEqual(colors['neighbor'], '#A64B00')
        self.assertEqual(colors['GHnamed'], '#606060')
