"""T009a pilot: distance scalars, exact LOO / out-of-family search, formal-equivalent A1, A2, B2."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from embedding_analysis.experiments.held_out import nie as formal_nie
from embedding_analysis.experiments.held_out.rejection import calculate as formal_rejection
from embedding_analysis.experiments.nie_pilot import ablation, dual_level, inputs, knn, loo
from embedding_analysis.experiments.nie_pilot.scores import KINDS, check_sorted, mean_cosine_distance, scalar


def unit(rng, n, d):
    x = rng.normal(size=(n, d)).astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def sorted_distances(rng, n, k):
    return np.sort(rng.uniform(0, 2, size=(n, k)), axis=1).astype(np.float32)


def synthetic_roles(seed=5, k=12):
    """Roles with family structure and per-model sorted neighbour distances."""
    rng = np.random.default_rng(seed)
    def meta(prefix, families, sizes, cls="P"):
        fam = np.repeat(families, sizes)
        return pd.DataFrame(dict(sequence_id=[f"{prefix}{i:04d}" for i in range(len(fam))], cazy_class=cls,
                                 cazy_family=fam))
    roles = dict(calibration=meta("c", ["K1", "K2", "K3"], [90, 60, 3]),
                 known_evaluation=meta("e", ["K1", "K2", "K3"], [80, 50, 4]),
                 held_out=meta("h", ["H1", "H2", "H3"], [5, 30, 12]))
    distances = {}
    for model, shift in [("esm2", 0.), ("direct", .25), ("conditioned", .5)]:
        distances[model] = {}
        for role, frame in roles.items():
            base = rng.gamma(2., .2, size=(len(frame), k)) + (shift if role == "held_out" else 0.)
            distances[model][role] = np.sort(base, axis=1).round(2).astype(np.float32)
    config = dict(calibration_target=.95, quantile_method="higher", rejection_bootstrap_replicates=40, seed=42,
                  rejection_k=10, models={m: dict(rejection=True) for m in distances})
    comparison = dict(baseline="direct", conditioned="conditioned")
    return roles, distances, config, comparison


class ScalarTests(unittest.TestCase):
    def test_three_scalars(self):
        d = np.array([[.1, .2, .4, .8]], dtype=np.float32)
        self.assertAlmostEqual(scalar(d, 3, "s_k")[0], np.float32(.4), places=7)
        self.assertAlmostEqual(scalar(d, 3, "mean_s_k")[0], np.mean(d[0, :3].astype(float)), places=12)
        self.assertAlmostEqual(scalar(d, 2, "mean_cos_k")[0], (.1 ** 2 + .2 ** 2) / 4, places=7)
        self.assertEqual(scalar(d, 1, "s_k")[0], scalar(d, 1, "mean_s_k")[0])
        with self.assertRaises(ValueError):
            scalar(d, 5, "s_k")
        with self.assertRaises(ValueError):
            check_sorted(d[:, ::-1])

    def test_mean_cos_equals_one_minus_mean_cosine(self):
        rng = np.random.default_rng(0)
        ref, q = unit(rng, 200, 16).astype(np.float64), unit(rng, 5, 16).astype(np.float64)
        dist = np.linalg.norm(q[:, None] - ref[None], axis=2)
        order = np.argsort(dist, axis=1)[:, :7]
        sd = np.take_along_axis(dist, order, axis=1)
        np.testing.assert_allclose(scalar(sd, 7, "mean_cos_k"), mean_cosine_distance(q, ref, order, 7), atol=1e-12)

    def test_s_k_is_rank_identical_to_float32(self):
        rng = np.random.default_rng(1)
        d = sorted_distances(rng, 500, 10)
        ours = scalar(d, 10, "s_k")
        np.testing.assert_array_equal(np.argsort(ours, kind="stable"), np.argsort(d[:, 9], kind="stable"))


class SearchTests(unittest.TestCase):
    def test_drop_self_cases(self):
        d = np.array([[0., .1, .2], [0., 0., .3], [.1, .2, .3]], dtype=np.float32)
        i = np.array([[0, 5, 6], [7, 1, 8], [4, 5, 6]])
        dd, ii, stats = knn.drop_self(d, i, 2)
        np.testing.assert_array_equal(ii, [[5, 6], [7, 8], [4, 5]])
        np.testing.assert_allclose(dd, [[.1, .2], [0., .3], [.1, .2]])
        self.assertEqual((stats["self_at_rank1"], stats["self_after_rank1"], stats["self_absent"]), (1, 1, 1))

    def test_loo_matches_brute_force(self):
        rng = np.random.default_rng(2)
        ref = unit(rng, 300, 8)
        ref[17] = ref[3]  # exact duplicate with another ID
        index = knn.protein_index(ref, 1)
        d, i, stats, _ = knn.loo_search(index, ref, 5, batch_size=64)
        r64 = ref.astype(np.float64)
        brute = np.linalg.norm(r64[:, None] - r64[None], axis=2)
        np.fill_diagonal(brute, np.inf)
        np.testing.assert_allclose(d, np.sort(brute, axis=1)[:, :5], atol=2e-5)
        self.assertFalse((i == np.arange(300)[:, None]).any())
        self.assertEqual(d[3, 0], 0.)
        self.assertGreaterEqual(stats["zero_distance_neighbor"], 2)

    def test_out_of_family_excludes_own_family_exactly(self):
        rng = np.random.default_rng(3)
        ref, q = unit(rng, 400, 8), unit(rng, 30, 8)
        ref_fam = rng.choice(["A", "B", "C", "D"], size=400)
        q_fam = rng.choice(["A", "B", "C"], size=30)
        d, i, _ = knn.out_of_family_search(ref, ref_fam, q, q_fam, 6, threads=1)
        self.assertFalse((ref_fam[i] == q_fam[:, None]).any())
        brute = np.linalg.norm(q.astype(np.float64)[:, None] - ref.astype(np.float64)[None], axis=2)
        brute[ref_fam[None, :] == q_fam[:, None]] = np.inf
        np.testing.assert_allclose(d, np.sort(brute, axis=1)[:, :6], atol=2e-5)
        # Same neighbours as a full-index search restricted to other families.
        full_d, full_i, _ = knn.full_search(knn.protein_index(ref, 1), q, ref, 400)
        for row in range(30):
            mask = ref_fam[full_i[row]] != q_fam[row]
            np.testing.assert_allclose(full_d[row][mask][:6], d[row], atol=2e-6)
        self.assertLess(knn.float64_error(q, ref, d, i), 2e-6)


class AblationTests(unittest.TestCase):
    def test_s10_reproduces_formal_tables(self):
        roles, distances, config, comparison = synthetic_roles()
        models = list(distances)
        scores = ablation.score_frames(roles, distances, "s_k", 10)
        summary, family, paired, _ = ablation.evaluate(scores, models, config, comparison)
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            (out / "tables").mkdir()
            formal = {m: {r: f.copy() for r, f in roles_.items()} for m, roles_ in scores.items()}
            _, points, _, draws = formal_rejection(formal, dict(config, comparison=comparison), out)
            formal_nie.calculate(formal, points, draws, dict(config, comparison=comparison), out)
            anchor = ablation.anchor(summary, paired, out / "tables")
        self.assertLess(anchor.abs_diff.max(), 1e-12)

    def test_identity_holds_for_every_distance(self):
        roles, distances, config, comparison = synthetic_roles()
        for kind in KINDS:
            for k in [1, 3, 10]:
                summary, _, _, _ = ablation.evaluate(ablation.score_frames(roles, distances, kind, k),
                                                     list(distances), config, comparison)
                self.assertLess(summary.identity_error.max(), 1e-12)
        # Without ties the rank rule NIE > 0.90 is the threshold rule d > tau_95.
        untied = {m: {r: (a + np.random.default_rng(9).uniform(0, 1e-4, a.shape[0])[:, None]).astype(np.float64)
                      for r, a in roles_.items()} for m, roles_ in distances.items()}
        summary, _, _, _ = ablation.evaluate(ablation.score_frames(roles, untied, "mean_s_k", 10),
                                             list(distances), config, comparison)
        self.assertEqual(summary.n_rank_threshold_mismatches.sum(), 0)

    def test_without_family_and_family_only_effects(self):
        roles, distances, config, comparison = synthetic_roles()
        scores = ablation.score_frames(roles, distances, "mean_s_k", 10)
        reduced = ablation.without_family(scores, "H2")
        self.assertNotIn("H2", set(reduced["direct"]["held_out"].cazy_family))
        self.assertEqual(len(reduced["direct"]["calibration"]), len(scores["direct"]["calibration"]))
        _, family, paired, _ = ablation.evaluate(reduced, list(distances), config, comparison)
        effects = ablation.family_only_effects(family, list(distances), comparison, replicates=200)
        row = effects[effects.metric.eq("nie") & effects.baseline.eq("direct")].iloc[0]
        self.assertAlmostEqual(row["mean"], paired.set_index("metric").loc["nie", "mean"], places=12)
        self.assertEqual(row.n_families, 2)

    def test_size_bins_and_fairness(self):
        np.testing.assert_array_equal(ablation.size_bin(np.array([1, 5, 6, 10, 11, 20, 21, 50, 51])),
                                      ["<=5", "<=5", "6-10", "6-10", "11-20", "11-20", "21-50", "21-50", ">50"])
        roles, distances, config, comparison = synthetic_roles()
        train = pd.DataFrame(dict(cazy_family=np.repeat(["K1", "K2", "K3"], [200, 8, 3])))
        by_kind = {kind: ablation.score_frames(roles, distances, kind, 10) for kind in KINDS}
        point, paired, per_family = ablation.fairness(roles, train, by_kind, list(distances), config, 30, 42)
        row = point[(point.model == "direct") & (point.distance == "s_k") & (point.size_bin == "<=5")].iloc[0]
        self.assertEqual((row.n_proteins, row.n_families), (4, 1))
        cal = by_kind["s_k"]["direct"]["calibration"].score.to_numpy()
        known = by_kind["s_k"]["direct"]["known_evaluation"]
        tau = np.quantile(cal, .95, method="higher")
        self.assertAlmostEqual(row.acceptance, (known.score[known.cazy_family.eq("K3")] <= tau).mean())
        everything = point[(point.size_bin == "all")]
        self.assertTrue((everything.n_proteins == 134).all())
        self.assertEqual(set(paired.distance), {"mean_s_k", "mean_cos_k"})
        self.assertTrue((paired.delta_acceptance_ci_lo <= paired.delta_acceptance_ci_hi).all())


class LooAndDualLevelTests(unittest.TestCase):
    def test_loo_background_identity_and_collapse(self):
        roles, distances, config, comparison = synthetic_roles()
        scores = ablation.score_frames(roles, distances, "s_k", 10)
        rng = np.random.default_rng(4)
        backgrounds = {m: {"known_calibration": scores[m]["calibration"].score.to_numpy(),
                           "train_loo": scores[m]["calibration"].score.to_numpy() * (.6 if m != "esm2" else 1.)
                           + rng.normal(0, 1e-3, len(scores[m]["calibration"]))}
                       for m in scores}
        points, paired = loo.diagnose(backgrounds, scores, list(scores), comparison, .95, replicates=100)
        p = points.set_index(["model", "background"])
        self.assertLess(p.identity_error.max(), 1e-10)
        self.assertLess(p.loc[("direct", "train_loo"), "known_evaluation_acceptance"],
                        p.loc[("direct", "known_calibration"), "known_evaluation_acceptance"])
        self.assertGreater(p.loc[("direct", "train_loo"), "known_evaluation_nie_median"], .3)
        self.assertEqual(set(paired.background), {"known_calibration", "train_loo", "train_loo_minus_known_calibration"})

    def test_dual_level_monotone_and_sanity(self):
        rng = np.random.default_rng(6)
        bg_f, bg_c = rng.gamma(2, .1, 500), rng.gamma(2, .1, 500) + .3
        known_oof = rng.gamma(2, .1, 400) + .3
        held = pd.DataFrame(dict(sequence_id=[f"h{i}" for i in range(60)], cazy_class="P",
                                 cazy_family=np.repeat(["A", "B"], [20, 40]), score=rng.gamma(2, .1, 60) + .35))
        probe = pd.DataFrame(dict(sequence_id=[f"p{i}" for i in range(80)], score=rng.gamma(2, .1, 80) + 1.2))
        result = dual_level.analyze("m", "s_k", bg_f, bg_c, known_oof, dict(held_out=held, non_target=probe), .95)
        thresholds, sets, separation, quadrants, families, proteins = result
        self.assertAlmostEqual(thresholds["known_eval_class_level_acceptance"], .95, delta=.05)
        self.assertLess(thresholds["threshold_family"], thresholds["threshold_class"])
        held_p = proteins[proteins.set.eq("held_out")]
        self.assertTrue((held_p.class_nie <= held_p.family_nie).all())
        order = np.argsort(held_p.d.to_numpy())
        self.assertTrue((np.diff(held_p.class_nie.to_numpy()[order]) >= 0).all())
        row = separation.iloc[0]
        # Both levels are monotone in d; only saturation at +1 (ties) can lose ranking information.
        self.assertGreaterEqual(row.auroc_d_protein, row.auroc_class_nie_protein)
        self.assertGreaterEqual(row.auroc_class_nie_protein, row.auroc_family_nie_protein)
        self.assertEqual(sets.n_gate_threshold_mismatches.max(), 0)
        self.assertEqual(quadrants.groupby("set").n.sum().to_dict(), {"held_out": 60, "non_target": 80})


class BoundaryTests(unittest.TestCase):
    def test_pilot_paths_stay_out_of_formal_outputs(self):
        root, formal = inputs.paths("/x/outputs", "cazy")
        self.assertEqual(root.as_posix(), "/x/outputs/cazy/_versions/pilot_t009a_nie_distance_cal")
        self.assertEqual(formal.as_posix(), "/x/outputs/cazy/held-out")

    def test_peptidase_non_target_is_paper_export(self):
        self.assertEqual(inputs.PROBES["peptidase"]["non_target"], "probes/non-peptidase-test_protein.embeddings.csv")
        self.assertNotIn("non-peptidase-protein_test", "".join(inputs.PROBES["peptidase"].values()))


if __name__ == "__main__":
    unittest.main()
