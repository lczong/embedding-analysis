"""NIE: mid-ranks, family weighting, its AUROC identity, and the shared bootstrap."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from embedding_analysis.experiments.held_out import nie
from embedding_analysis.experiments.held_out.arrow_plot import direction
from embedding_analysis.experiments.held_out.bootstrap import calibration_family_bootstrap
from embedding_analysis.experiments.held_out.rejection import calculate as rejection


def frame(prefix, families, scores):
    return pd.DataFrame(dict(sequence_id=[f"{prefix}{i}" for i in range(len(scores))], cazy_family=families,
                             cazy_class="P", score=np.asarray(scores, float)))


def fixture(seed=3):
    """Rounded scores give ties within and between roles; family sizes differ."""
    rng = np.random.default_rng(seed)
    scores = {}
    for model, shift in [("direct", .3), ("conditioned", .9)]:
        scores[model] = dict(
            calibration=frame("c", np.repeat(["K1", "K2"], [120, 81]), rng.normal(size=201).round(1)),
            known_evaluation=frame("e", np.repeat(["K1", "K2"], [90, 60]), rng.normal(size=150).round(1)),
            held_out=frame("h", np.repeat(["H1", "H2", "H3"], [3, 40, 12]), (rng.normal(size=55)+shift).round(1)))
    config = dict(models={m: dict(rejection=True) for m in scores}, calibration_target=.95, quantile_method="higher",
                  rejection_k=10, rejection_bootstrap_replicates=60, seed=42,
                  comparison=dict(baseline="direct", conditioned="conditioned"))
    return scores, config


class NieTests(unittest.TestCase):
    def test_arrow_direction_uses_nae_sign_and_r95_tolerance(self):
        data = pd.DataFrame(dict(direct_centroid_nae=[.1, .1, .1, .5, .5],
                                 conditioned_centroid_nae=[.4, .4, .4, .5, .2],
                                 direct_rejection=[.5, .5, .5, .5, .5],
                                 conditioned_rejection=[.9, .45, .44, .9, .9]))
        # -5 pp exactly still counts as keeping isolation; no NAE gain is "none" whatever R95 does.
        self.assertEqual(direction(data).tolist(), ["gain", "gain", "trade", "none", "none"])

    def test_midrank_counts_ties_one_half(self):
        np.testing.assert_array_equal(nie.midrank([3., 1., 2., 2.], [0., 1., 2., 2.5, 9.]), [0, .125, .5, .75, 1])
        np.testing.assert_array_equal(nie.isolation_excess([1., 2.], [0., 1., 1.5, 3.]), [-1, -.5, 0, 1])

    def test_calibration_set_has_zero_mean(self):
        values = np.array([1., 1., 2., 5., 5., 5.])
        self.assertAlmostEqual(nie.isolation_excess(values, values).mean(), 0, places=15)

    def test_tables_match_definition_and_auroc(self):
        scores, config = fixture()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            (output / "tables").mkdir()
            _, points, _, draws = rejection(scores, config, output)
            family, effects = nie.calculate(scores, points, draws, config, output)
            summary = pd.read_csv(output / "tables/nie_summary.csv").set_index("model")
            proteins = pd.read_csv(output / "tables/nie_per_protein.csv.gz")
        for model, roles in scores.items():
            cal, held = roles["calibration"].score.to_numpy(), roles["held_out"]
            pairs = np.sign(held.score.to_numpy()[:, None] - cal).mean(axis=1)
            by_family = [pairs[held.cazy_family.eq(f)].mean() for f in ["H1", "H2", "H3"]]
            self.assertAlmostEqual(summary.nie_mean[model], np.mean(by_family), places=12)
            self.assertNotAlmostEqual(summary.nie_mean[model], pairs.mean(), places=3)
            self.assertLess(abs((summary.nie_mean[model]+1)/2 - summary.auroc_calibration_vs_held_out[model]), 1e-12)
            np.testing.assert_allclose(family[family.model.eq(model)].nie, by_family)
        self.assertEqual(len(proteins), 2*(55+150))
        np.testing.assert_allclose(proteins.NIE, 2*proteins.U - 1)
        self.assertAlmostEqual(effects["mean"].iloc[0], summary.nie_mean["conditioned"]-summary.nie_mean["direct"])

    def test_rank_rule_equals_threshold_rule_without_ties(self):
        for size in [13105, 9722]:
            cal = np.arange(size, dtype=float)
            threshold = np.quantile(cal, .95, method="higher")
            query = np.r_[cal, cal+.5]
            np.testing.assert_array_equal(nie.midrank(cal, query) > .95, query > threshold)

    def test_bootstrap_recalibrates_and_keeps_rejection_draws(self):
        scores, _ = fixture()
        models = list(scores)
        cal = {m: scores[m]["calibration"] for m in models}
        held = {m: scores[m]["held_out"] for m in models}
        rates, thresholds, isolation = calibration_family_bootstrap(cal, held, models, .95, 25, 42)
        rng = np.random.default_rng(42)
        groups = list(cal["direct"].groupby("cazy_family").indices.values())
        families = list(held["direct"].groupby("cazy_family").indices.values())
        for b in range(25):
            sample = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
            picks = rng.integers(3, size=3)
            for j, model in enumerate(models):
                c, h = cal[model].score.to_numpy()[sample], held[model].score.to_numpy()
                self.assertEqual(thresholds[b, j], np.quantile(c, .95, method="higher"))
                rejected = np.array([(h[g] > thresholds[b, j]).mean() for g in families])
                self.assertAlmostEqual(rates[b, j], rejected[picks].mean())
                ranks = np.sign(h[:, None]-c).mean(axis=1)
                self.assertAlmostEqual(isolation[b, j], np.array([ranks[g].mean() for g in families])[picks].mean())


if __name__ == "__main__":
    unittest.main()
