"""Hand-checked cases for local density ratios, mid-ranks, thresholds and paired resampling."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from embedding_analysis.experiments.coverage import readouts, scores
from embedding_analysis.experiments.coverage.data import normalized
from embedding_analysis.experiments.held_out.data import normalized_embeddings
from embedding_analysis.experiments.held_out.bootstrap import calibration_family_bootstrap


def line(*values):
    """Points on a line, embedded in 2-D so FAISS distances are hand-checkable."""
    return np.array([[v, 0.] for v in values], dtype=np.float32)


class ScoreTests(unittest.TestCase):
    def test_leave_one_out_kth_distance_excludes_self_by_index(self):
        train = line(0, 1, 3, 7)
        loo = scores.train_loo(train, [1, 2], threads=1)
        np.testing.assert_allclose(loo[1], [1, 1, 2, 4], atol=1e-12)
        np.testing.assert_allclose(loo[2], [3, 2, 3, 6], atol=1e-12)

    def test_duplicates_give_zero_not_next_distinct_distance(self):
        # Three copies: LOO k=1 and k=2 are 0 for each copy although self is also at 0.
        train = line(5, 5, 5, 6, 9)
        loo = scores.train_loo(train, [1, 2, 3], threads=1)
        np.testing.assert_allclose(loo[1], [0, 0, 0, 1, 3], atol=1e-12)
        np.testing.assert_allclose(loo[2], [0, 0, 0, 1, 4], atol=1e-12)
        np.testing.assert_allclose(loo[3], [1, 1, 1, 1, 4], atol=1e-12)

    def test_drop_self_when_self_is_missing_from_candidates(self):
        # Many duplicates can push the self index out of the returned k+1 candidates.
        indices = np.array([[4, 5, 6], [1, 4, 5]])
        kept, missing = scores.drop_self(indices, np.array([0, 1]))
        np.testing.assert_array_equal(kept, [[4, 5], [4, 5]])
        self.assertEqual(missing, 1)

    def test_float64_distances_resolve_float32_duplicate_noise(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(300, 64)).astype(np.float32)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        train = np.vstack([x, x[:50]])
        loo = scores.train_loo(train, [1], threads=1)[1]
        self.assertTrue((loo[:50] == 0).all() and (loo[300:] == 0).all())
        self.assertTrue((loo[50:300] > .1).all())

    def test_density_ratio_by_hand(self):
        train = line(0, 1, 3, 7)
        loo = scores.train_loo(train, [2], threads=1)
        query = scores.query_neighbors(train, line(2), [2], threads=1)
        # Neighbors of 2 are 1 and 3, both at distance 1; their LOO 2-distances are 2 and 3.
        np.testing.assert_allclose(query["d64"][2], [1.])
        denominator = scores.local_scale(query["indices"], loo, 2)
        np.testing.assert_allclose(denominator, [2.5])
        np.testing.assert_allclose(scores.density_ratio(query["d64"][2], denominator, 0.), [.4])

    def test_floor_applies_only_to_small_denominators_and_zero_over_zero_is_zero(self):
        d, scale = np.array([0., .2, .2]), np.array([0., 0., .4])
        np.testing.assert_allclose(scores.density_ratio(d, scale, .1), [0., 2., .5])
        with self.assertRaises(ValueError):
            scores.density_ratio(d, scale, 0.)

    def test_floor_is_train_only_quantile_of_positive_distances(self):
        loo = np.array([0., 0., 0., .1, .2, .3])
        self.assertAlmostEqual(scores.denominator_floor(loo, .5, 1e-3), .2)
        self.assertEqual(scores.denominator_floor(np.array([0., 1e-9]), .5, 1e-3), 1e-3)


class ReaderTests(unittest.TestCase):
    def test_reader_is_bitwise_identical_to_the_formal_one_and_aligns_by_id(self):
        x = np.random.default_rng(6).normal(size=(30, 8)).astype(np.float32)
        ids = [f"p{i:02d}" for i in range(30)]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "x.csv"
            shuffled = np.random.default_rng(7).permutation(30)
            pd.DataFrame(x[shuffled], index=np.array(ids)[shuffled]).to_csv(path, header=False)
            ours, _ = normalized(path, pd.Series(ids), 8, 7)
            formal, _ = normalized_embeddings(path, pd.DataFrame(dict(sequence_id=ids)), 8, Path(folder) / "c.npy", "h", 7)
            np.testing.assert_array_equal(ours, formal)
            np.testing.assert_allclose(ours[3], x[3] / np.linalg.norm(x[3]), atol=1e-6)
            with self.assertRaises(ValueError):
                normalized(path, pd.Series(ids[:-1]), 8, 7)


class ReadoutTests(unittest.TestCase):
    def test_midrank_counts_half_for_ties(self):
        np.testing.assert_allclose(readouts.midrank([1, 2, 2, 4], [0, 1, 2, 3, 5]), [0, .125, .5, .75, 1])

    def test_mean_midrank_is_calibration_auroc_with_weights(self):
        rng = np.random.default_rng(1)
        cal, query = rng.integers(0, 9, 101).astype(float), rng.integers(3, 14, 57).astype(float)
        weights = rng.random(57)
        u = np.average(readouts.midrank(cal, query), weights=weights)
        expected = roc_auc_score(np.r_[np.zeros(101), np.ones(57)], np.r_[cal, query],
                                 sample_weight=np.r_[np.ones(101), weights])
        self.assertAlmostEqual(u, expected, places=12)

    def test_threshold_matches_numpy_higher_for_counts(self):
        rng = np.random.default_rng(2)
        for n in [19, 20, 21, 40, 101, 997]:
            x = np.round(rng.random(n), 2)
            sample = rng.integers(n, size=n)
            counts = np.bincount(sample, minlength=n)[None]
            actual = readouts.count_thresholds(x, counts, .95)[0]
            self.assertEqual(actual, np.quantile(x[sample], .95, method="higher"))

    def test_count_auroc_matches_explicit_resample(self):
        rng = np.random.default_rng(3)
        null, query = rng.integers(0, 30, 80).astype(float), rng.integers(10, 40, 50).astype(float)
        a, b = rng.integers(80, size=80), rng.integers(50, size=50)
        actual = readouts.count_auroc(null, query, np.bincount(a, minlength=80)[None], np.bincount(b, minlength=50)[None])[0]
        expected = roc_auc_score(np.r_[np.zeros(80), np.ones(50)], np.r_[null[a], query[b]])
        self.assertAlmostEqual(actual, expected, places=12)

    def test_calibration_counts_preserve_family_sizes(self):
        families = np.array(["A"]*5 + ["B"] + ["C"]*3)
        counts = readouts.stratified_counts(families, 50, np.random.default_rng(4))
        self.assertTrue((counts[:, :5].sum(1) == 5).all() and (counts[:, 5] == 1).all() and (counts[:, 6:].sum(1) == 3).all())

    def test_identical_spaces_have_zero_paired_difference(self):
        rng = np.random.default_rng(5)
        draws = readouts.boundary_draws(np.repeat(["A", "B"], 20), 30, {"ood": 25}, 40, 42)
        data = dict(calibration=rng.random(40), known_evaluation=rng.random(30), probe=rng.random(25))
        one, two = [readouts.boundary_bootstrap(data, draws, "ood", .95) for _ in range(2)]
        for key in one:
            np.testing.assert_array_equal(one[key], two[key])
        self.assertGreater(one["auroc"].std(), 0)

    def test_family_auroc_weights_families_equally(self):
        known = np.arange(10.)
        held = np.array([20., -1., -1., -1.])
        labels = np.array(["F1", "F2", "F2", "F2"])
        self.assertAlmostEqual(readouts.family_auroc(known, held, labels), .5)

    def test_verdict_needs_direction_and_both_intervals(self):
        row = lambda system, mean, lo, hi: dict(system=system, mean=mean, ci_lo=lo, ci_hi=hi)
        good = [row("cazy", .1, .05, .2), row("peptidase", .2, .1, .3)]
        self.assertEqual(readouts.verdict(good), "supported")
        self.assertEqual(readouts.verdict([good[0], row("peptidase", .1, -.01, .2)]), "not supported")
        self.assertEqual(readouts.verdict([good[0], row("peptidase", -.1, -.2, -.05)]), "not supported")
        self.assertEqual(readouts.verdict([row(s, -.1, -.2, -.05) for s in ["cazy", "peptidase"]]), "opposite supported")
        with self.assertRaises(ValueError):
            readouts.verdict(good[:1])


    def test_existing_family_bootstrap_shares_draws_across_statistics(self):
        ids = [f"c{i:02d}" for i in range(40)]
        cal = pd.DataFrame(dict(sequence_id=ids, cazy_family=np.repeat(["A", "B"], 20), score=np.arange(40.)))
        held = pd.DataFrame(dict(sequence_id=["h1", "h2", "h3"], cazy_family=["X", "Y", "Y"], score=[39., 10., 50.]))
        double = lambda f: f.assign(score=f.score*2)
        rates, _ = calibration_family_bootstrap(dict(a=cal, b=double(cal)), dict(a=held, b=double(held)),
                                                ["a", "b"], .95, 30, 42)
        alone, _ = calibration_family_bootstrap(dict(a=cal), dict(a=held), ["a"], .95, 30, 42)
        np.testing.assert_array_equal(rates[:, 0], rates[:, 1])
        np.testing.assert_array_equal(rates[:, 0], alone[:, 0])


if __name__ == "__main__":
    unittest.main()
