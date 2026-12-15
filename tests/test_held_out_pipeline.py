"""Small raw-input end-to-end regression, including a cached primary-k change."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from embedding_analysis.experiments.held_out.config import default_config, load_config
from embedding_analysis.experiments.held_out.pipeline import analyze
from embedding_analysis.experiments.held_out.local import analyze_local
from embedding_analysis.experiments.held_out.results import Results, validate_local_provenance
from embedding_analysis.experiments.held_out.validation import digest, write_json


def raw_fixture(root):
    config = load_config(default_config("analysis.json"))
    config.update(expected_counts={}, parent_M=[1, 3], parent_curve_M=[1, 3], sensitivity_M=[3],
                  paired_parent_M=3, rejection_k=10, rejection_ks=[1, 3, 10],
                  parent_bootstrap_replicates=1000, rejection_bootstrap_replicates=200, threads=1)
    config["local"]["family_count"] = 3
    config["local"]["tsne"].update(perplexity=5, max_iter=300)
    config["local"]["mds"]["max_iter"] = 40
    rng = np.random.default_rng(27)
    metadata = {}
    for role in ["train", "test", "held_out"]:
        families = ["GH9", "GT9"] if role == "held_out" else ["GH1", "GH2", "GT1", "GT2"]
        rows = [(f"{role}_{family}_{i}", family[:2], family) for family in families for i in range(6)]
        metadata[role] = pd.DataFrame(rows, columns=["sequence_id", "cazy_class", "cazy_family"])
        path = root / config["metadata"][role]
        path.parent.mkdir(parents=True, exist_ok=True)
        metadata[role].to_csv(path, sep="\t", index=False)
    for spec in config["models"].values():
        spec["dimension"] = 8
        for role, relative in spec["embeddings"].items():
            vectors = rng.normal(size=(len(metadata[role]), 8))
            vectors[:, 0] += np.where(metadata[role].cazy_class.eq("GH"), 2., -2.)
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(vectors, index=metadata[role].sequence_id).to_csv(path, header=False)
    return config


class PipelineTests(unittest.TestCase):
    def test_mean_invalidates_kth_cache(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            data, output = root / "data", root / "output"
            config = raw_fixture(data)
            config.pop("distance_aggregation")
            analyze(config, data, output)
            path = output / "artifacts/scores/direct_nca/knn_held_out.csv.gz"
            kth = pd.read_csv(path)
            analyze(dict(config, distance_aggregation="mean"), data, output)
            mean = pd.read_csv(path)
            np.testing.assert_array_equal(mean.score_k1.to_numpy(np.float32), kth.score_k1.to_numpy(np.float32))
            self.assertTrue((mean.score_k10 < kth.score_k10).all())
            Results(output, "statistics").path("tables/nie_summary.csv")

    def test_complete_workflow_and_primary_k_cache_reuse(self):
        from embedding_analysis.experiments.held_out.absolute_plot import plot_absolute
        from embedding_analysis.experiments.held_out.arrow_plot import plot_arrows
        from embedding_analysis.experiments.held_out.gallery import build_gallery, published_figures
        from embedding_analysis.experiments.held_out.local_plot import plot_local
        from embedding_analysis.experiments.held_out.plotting import plot_all

        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            data, output = root / "data", root / "output"
            config = raw_fixture(data)
            config_path = root / "analysis.json"
            write_json(config_path, config)
            analyze(config_path, data, output)
            analyze_local(config_path, data, output)
            scores = output / "artifacts/scores/direct_nca/knn_held_out.csv.gz"
            saved_hash = digest(scores)
            self.assertNotIn("score", pd.read_csv(scores).columns)
            local_hashes = json.loads((output / "artifacts/audit/local_result_manifest.json").read_text())
            # The primary k changes, but the distance cache and local coordinates are reusable.
            config["rejection_k"] = 3
            write_json(config_path, config)
            with patch("embedding_analysis.experiments.held_out.pipeline.protein_neighbors", side_effect=AssertionError("Unexpected kNN recompute")):
                analyze(config_path, data, output)
            self.assertEqual(digest(scores), saved_hash)
            results = Results(output, "statistics", "local")
            validate_local_provenance(results)
            for name, checksum in local_hashes.items():
                self.assertEqual(digest(output / name), checksum)
            self.assertNotIn("tables/local_selected_families.csv",
                             json.loads((output / "artifacts/audit/result_manifest.json").read_text()))
            main = results.csv("tables/rejection_per_family.csv").sort_values(["model", "cazy_family"])
            grid = results.csv("tables/k_sensitivity_per_family.csv")
            grid = grid[grid.k.eq(3)].sort_values(["model", "cazy_family"])
            np.testing.assert_array_equal(main.rejection, grid.rejection)
            isolation = results.csv('tables/nie_per_family.csv').sort_values(['model', 'cazy_family'])
            np.testing.assert_allclose(isolation.nie, grid.nie, atol=1e-15)
            style = json.loads(default_config("plotting.json").read_text())
            style["dpi"] = 40
            style_path = root / "plotting.json"
            write_json(style_path, style)
            plot_all(output, style_path)
            plot_absolute(output, style_path)
            plot_arrows(output, style_path)
            for stem in ['arrows_centroid_nae_rejection95', 'arrows_centroid_nae_mean_nie',
                         'centroid_nae_bands', 'acceptance_rejection_full', 'acceptance_rejection_zoom']:
                for suffix in ['png', 'pdf', 'svg']:
                    self.assertTrue((output / f'figures/{stem}.{suffix}').is_file())
            # The direction-coloured variant goes to its own folder and leaves the gallery alone.
            plot_arrows(output, {**style, "arrow_color": "direction"}, destination=root / "direction")
            variant = json.loads((root / "direction/artifacts/audit/arrow_figure_manifest.json").read_text())
            self.assertEqual([o["path"] for o in variant["outputs"]],
                             ["figures/arrows_centroid_nae_rejection95_direction.png"])
            self.assertEqual(sum(variant["outputs"][0]["direction_counts"].values()),
                             len(results.csv("tables/paired_family_effects.csv")))
            plot_local(output, style_path)
            # A stale grid image must not return to the gallery after changing the grid.
            stale = output / "figures/k_sensitivity/k99_per_family.png"
            stale.write_bytes(b"not a current output")
            build_gallery(output)
            self.assertNotIn("k_sensitivity/k99_per_family.png", published_figures(output))
            self.assertEqual(len(published_figures(output)), 25)
            self.assertEqual(len(list(output.glob("index*.html"))), 3)
            self.assertNotIn("k = 99", (output / "index_sensitivity.html").read_text())
            self.assertEqual((output / "index_local.html").read_text().count('class="family-row"'), 2)
            with (output / 'tables/paired_family_effects.csv').open('a') as stream:
                stream.write('\n')
            current = published_figures(output)
            self.assertNotIn('paired_absolute_values.png', current)
            self.assertIn('local_tsne_shared_scale/GH9.png', current)
