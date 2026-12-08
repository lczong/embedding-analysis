"""Calibrated readouts, paired intervals, anchors and fixed-rule verdicts for both systems."""
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from ..held_out.bootstrap import calibration_family_bootstrap, interval, sign_counts
from ..held_out.rejection import evaluate_threshold, tradeoff_curve
from ..held_out.validation import digest, require, versions, write_json
from . import config as settings
from . import readouts, scores

KNOWN = ["calibration", "known_evaluation"]
STATISTICS = ["global", "lof"]


def effect(point, draws, **keys):
    low, high = interval(draws)
    return dict(**keys, mean=float(point), ci_lo=float(low), ci_hi=float(high),
                excludes_zero=bool(low > 0 or high < 0))


class Space:
    """Saved scores of one space; the ratio is rebuilt here so the floor stays explicit."""
    def __init__(self, config, system, space):
        spec = config["spaces"][space]
        self.path = settings.output_root(config, system) / "artifacts/spaces" / spec["route"]
        self.manifest = json.loads((self.path / "manifest.json").read_text())
        self.tables = {p.name[len("scores_"):-len(".csv.gz")]: pd.read_csv(p, float_precision="round_trip")
                       for p in sorted(self.path.glob("scores_*.csv.gz"))}
        with np.load(self.path / "train_loo.npz") as data:
            self.loo = {k: data[f"d{k}"] for k in config["ks"]}
        self.lof = config["lof"]
        self.floors = {k: self.floor(k, self.lof["floor_quantile"]) for k in config["ks"]}

    def floor(self, k, quantile):
        minimum = self.lof["floor_minimum"]
        return minimum if quantile == 0 else scores.denominator_floor(self.loo[k], quantile, minimum)

    def values(self, role, statistic, k, floor=None):
        table = self.tables[role]
        if statistic == "global":
            return table[f"d32_k{k}"].to_numpy()
        if statistic == "global_float64":
            return table[f"d64_k{k}"].to_numpy()
        return scores.density_ratio(table[f"d64_k{k}"].to_numpy(), table[f"scale_k{k}"].to_numpy(),
                                    self.floors[k] if floor is None else floor)


def denominators(config, system, spaces):
    rows = []
    for name, space in spaces.items():
        for k in config["ks"]:
            loo, floor = space.loo[k], space.floors[k]
            common = dict(system=system, space=name, k=k, floor=floor, train_n=len(loo),
                          train_loo_exact_zero=int((loo == 0).sum()), train_loo_below_1e6=int((loo < 1e-6).sum()),
                          train_loo_below_1e3=int((loo < 1e-3).sum()), train_loo_median=float(np.median(loo)))
            for role, table in space.tables.items():
                scale = table[f"scale_k{k}"].to_numpy()
                rows.append(dict(common, role=role, n=len(scale), denominator_zero=int((scale == 0).sum()),
                                 denominator_below_1e3=int((scale < 1e-3).sum()), floored=int((scale < floor).sum()),
                                 denominator_min=float(scale.min()), denominator_median=float(np.median(scale)),
                                 query_distance_below_1e3=int((table[f"d64_k{k}"] < 1e-3).sum())))
    return pd.DataFrame(rows)


def boundary(config, system, spaces):
    target, replicates, seed = config["calibration_target"], config["bootstrap_replicates"], config["seed"]
    root = settings.output_root(config, system)
    sampling = json.loads((root / "artifacts/boundary_sampling.json").read_text())
    first = next(iter(spaces.values()))
    for space in spaces.values():
        for role in [*KNOWN, *settings.PROBES]:
            require(space.tables[role].sequence_id.equals(first.tables[role].sequence_id), f"Unaligned {role} IDs")
    subsets = {(p, "full"): np.arange(len(first.tables[p])) for p in settings.PROBES}
    for probe in settings.PROBES:
        rows = np.sort(pd.Index(first.tables[probe].sequence_id).get_indexer(sampling[probe]["ids"]))
        require((rows >= 0).all(), "Sampled ID missing")
        subsets[(probe, "sample3145")] = rows
    cohorts = {f"{p}/{s}": (p, s, rows) for (p, s), rows in subsets.items()}
    draws = readouts.boundary_draws(first.tables["calibration"].cazy_family.to_numpy(),
                                    len(first.tables["known_evaluation"]),
                                    {key: len(v[2]) for key, v in cohorts.items()}, replicates, seed)
    if "ood_alternate" in first.tables:
        require(first.tables["ood_alternate"].sequence_id.equals(first.tables["ood"].sequence_id), "Unaligned alternates")
        cohorts["ood_alternate/full"] = ("ood_alternate", "full", np.arange(len(first.tables["ood"])))
        draws["probe"]["ood_alternate/full"] = draws["probe"]["ood/full"]
    points, store = [], {}
    for name, space in spaces.items():
        for statistic in STATISTICS:
            for k in config["ks"]:
                known = {r: space.values(r, statistic, k) for r in KNOWN}
                for key, (probe, subset, rows) in cohorts.items():
                    data = dict(known, probe=space.values(probe, statistic, k)[rows])
                    point = readouts.boundary_point(data, target)
                    labels = np.r_[np.zeros(len(known["calibration"])), np.ones(len(rows))]
                    reference = roc_auc_score(labels, np.r_[known["calibration"], data["probe"]])
                    require(abs(reference - point["mean_u"]) < 1e-12, "Mean mid-rank differs from calibration AUROC")
                    labels = np.r_[np.zeros(len(known["known_evaluation"])), np.ones(len(rows))]
                    reference_known = roc_auc_score(labels, np.r_[known["known_evaluation"], data["probe"]])
                    require(abs(reference_known - point["auroc"]) < 1e-12, "AUROC implementations differ")
                    sampled = readouts.boundary_bootstrap(data, draws, key, target)
                    store[name, statistic, k, key] = point, sampled
                    record = dict(system=system, space=name, statistic=statistic, k=k, probe=probe, subset=subset,
                                  n=len(rows), **point, calibration_auroc_error=abs(reference - point["mean_u"]),
                                  mean_u_minus_auroc=point["mean_u"] - point["auroc"])
                    for metric, values in sampled.items():
                        record[f"{metric}_ci_lo"], record[f"{metric}_ci_hi"] = interval(values)
                    points.append(record)
        print(f"{system}: boundary {name} complete", flush=True)

    def difference(a, b, metric, **keys):
        (pa, da), (pb, db) = store[a], store[b]
        return effect(pa[metric] - pb[metric], da[metric] - db[metric], system=system, metric=metric,
                      value_a=pa[metric], value_b=pb[metric], **keys)

    paired, statistics = [], []
    for key, (probe, subset, _) in cohorts.items():
        for k in config["ks"]:
            for metric in ["auroc", "r95", "mean_u"]:
                for statistic in STATISTICS:
                    for a, b in config["comparisons"]["boundary"]:
                        paired.append(difference((a, statistic, k, key), (b, statistic, k, key), metric, comparison=f"{a} - {b}",
                                                 statistic=statistic, k=k, probe=probe, subset=subset))
                for name in spaces:
                    statistics.append(difference((name, "lof", k, key), (name, "global", k, key), metric, comparison="lof - global",
                                                 space=name, k=k, probe=probe, subset=subset))
    return pd.DataFrame(points), pd.DataFrame(paired), pd.DataFrame(statistics)


def silhouettes(config, system, spaces):
    frame = pd.concat([pd.read_csv(s.path / "silhouette_samples.csv.gz").assign(space=n) for n, s in spaces.items()])
    summary = frame.groupby(["dataset_role", "space"], sort=False).silhouette.agg(["count", "mean", "median"]).reset_index()
    paired = []
    for probe in settings.PROBES:
        wide = frame[frame.dataset_role.eq(probe)].pivot(index="sequence_id", columns="space", values="silhouette")
        rows = np.random.default_rng(config["seed"]).integers(len(wide), size=(config["bootstrap_replicates"], len(wide)))
        medians = {s: np.array([np.median(wide[s].to_numpy()[r]) for r in rows]) for s in ["L0", "L1", "Original L2"]}
        for a, b in config["comparisons"]["boundary"]:
            paired.append(effect(wide[a].median() - wide[b].median(), medians[a] - medians[b], system=system,
                                 metric="silhouette_median", comparison=f"{a} - {b}", probe=probe))
    return summary.assign(system=system), pd.DataFrame(paired)


def held_out(config, system, spaces):
    target, replicates, seed = config["calibration_target"], config["bootstrap_replicates"], config["seed"]
    names = [n for n, s in config["spaces"].items() if "held_out_model" in s]
    frames = {}
    for k in config["ks"]:
        for statistic in STATISTICS:
            for name in names:
                frames[name, statistic, k] = {role: spaces[name].tables[role][["sequence_id", "cazy_class", "cazy_family"]].assign(
                    score=spaces[name].values(role, statistic, k)) for role in [*KNOWN, "held_out"]}
    keys = list(frames)
    rates, thresholds = calibration_family_bootstrap({k: frames[k]["calibration"] for k in keys},
                                                     {k: frames[k]["held_out"] for k in keys}, keys, target, replicates, seed)
    rates = dict(zip(keys, rates.T))
    held = frames[keys[0]]["held_out"]
    groups = list(held.groupby("cazy_family", sort=True).indices.values())
    rng = np.random.default_rng(seed)
    known_counts = readouts.simple_counts(len(frames[keys[0]]["known_evaluation"]), replicates, rng)
    family_sample = rng.integers(len(groups), size=(replicates, len(groups)))
    points, families, aurocs, fixed = [], [], {}, {}
    for j, key in enumerate(keys):
        name, statistic, k = key
        cal, known, query = [frames[key][r] for r in [*KNOWN, "held_out"]]
        family, point = evaluate_threshold(cal, known, query, target, "higher")
        _, area = tradeoff_curve(known, query, point["threshold"])
        weights = readouts.family_weights(query.cazy_family.to_numpy())
        u = readouts.midrank(cal.score, query.score)
        mean_u = float(np.average(u, weights=weights))
        reference = roc_auc_score(np.r_[np.zeros(len(cal)), np.ones(len(query))], np.r_[cal.score, query.score],
                                  sample_weight=np.r_[np.ones(len(cal)), weights])
        require(abs(reference - mean_u) < 1e-12, "Weighted mean mid-rank differs from calibration AUROC")
        order = np.argsort(known.score.to_numpy(), kind="stable")
        ordered = known.score.to_numpy()[order]
        left, right = [np.searchsorted(ordered, query.score, side) for side in ["left", "right"]]
        sampled = np.empty(replicates)
        for b in range(replicates):
            cumulative = np.r_[0, np.cumsum(known_counts[b][order], dtype=np.int64)] / len(order)
            value = (cumulative[left] + cumulative[right]) / 2
            sampled[b] = np.array([value[g].mean() for g in groups])[family_sample[b]].mean()
        aurocs[key] = area, sampled
        family = family.sort_values("cazy_family").reset_index(drop=True)
        known_rank = readouts.midrank(known.score, query.score)
        family["auroc"] = [known_rank[g].mean() for g in groups]
        family["mean_u"] = [u[g].mean() for g in groups]
        fixed[key] = family.rejection.to_numpy()
        families.append(family.assign(system=system, space=name, statistic=statistic, k=k))
        lo, hi = interval(rates[key])
        alo, ahi = interval(sampled)
        points.append(dict(system=system, space=name, statistic=statistic, k=k, **point, r95_ci_lo=lo, r95_ci_hi=hi,
                           auroc=area, auroc_ci_lo=alo, auroc_ci_hi=ahi, mean_u=mean_u, signed_u=2*mean_u - 1,
                           calibration_auroc_error=abs(reference - mean_u), mean_u_minus_auroc=mean_u - area))

    def differences(a, b, **info):
        delta = fixed[a] - fixed[b]
        yield effect(delta.mean(), rates[a] - rates[b], system=system, metric="r95", **info, **sign_counts(delta))
        yield effect(aurocs[a][0] - aurocs[b][0], aurocs[a][1] - aurocs[b][1], system=system, metric="auroc", **info)

    paired = []
    a, b = config["comparisons"]["held_out"]
    for k in config["ks"]:
        for statistic in STATISTICS:
            paired += differences((a, statistic, k), (b, statistic, k), comparison=f"{a} - {b}", statistic=statistic, k=k)
        for name in names:
            paired += differences((name, "lof", k), (name, "global", k), comparison="lof - global", space=name, k=k)
    return pd.DataFrame(points), pd.DataFrame(paired), pd.concat(families, ignore_index=True)


def sensitivity(config, system, spaces):
    """Point estimates under other denominator floors, and float64 global distances."""
    target, rows = config["calibration_target"], []
    for name, space in spaces.items():
        for k in config["ks"]:
            variants = [("global", None, None), ("global_float64", None, None)]
            variants += [("lof", q, space.floor(k, q)) for q in sorted([*config["lof"]["sensitivity_quantiles"], config["lof"]["floor_quantile"]])]
            for statistic, quantile, floor in variants:
                known = {r: space.values(r, statistic, k, floor) for r in KNOWN}
                for role in [*settings.PROBES, *(["held_out"] if "held_out" in space.tables else [])]:
                    values = space.values(role, statistic, k, floor)
                    cut = readouts.threshold(known["calibration"], target)
                    weights = readouts.family_weights(space.tables[role].cazy_family.to_numpy()) if role == "held_out" else None
                    rows.append(dict(system=system, space=name, k=k, statistic=statistic, floor_quantile=quantile, floor=floor, role=role,
                                     auroc=readouts.auroc(known["known_evaluation"], values, weights),
                                     r95=float(np.average(values > cut, weights=weights))))
    return pd.DataFrame(rows)


def anchors(config, system, spaces, points, paired, families):
    formal = Path(config["formal_root"].format(system=system)) / "tables"
    models = {s["held_out_model"]: n for n, s in config["spaces"].items() if "held_out_model" in s}
    rows = []
    def add(name, expected, obtained):
        rows.append(dict(system=system, anchor=name, expected=expected, obtained=obtained, absolute_error=abs(expected - obtained)))
    ours = points[points.statistic.eq("global")].set_index(["space", "k"])
    for record in pd.read_csv(formal / "rejection_operating_points.csv").itertuples():
        row = ours.loc[(models[record.model], record.k)]
        for label, a, b in [("threshold", record.threshold, row.threshold), ("known_acceptance", record.known_acceptance, row.known_acceptance),
                            ("R95", record.heldout_rejection, row.rejection_macro), ("R95 CI low", record.ci_lo, row.r95_ci_lo),
                            ("R95 CI high", record.ci_hi, row.r95_ci_hi), ("AUROC", record.roc_auc, row.auroc)]:
            add(f"{models[record.model]} k={record.k} {label}", a, b)
    for record in pd.read_csv(formal / "k_sensitivity_operating_points.csv").itertuples():
        if record.k in config["ks"] and record.k != config["primary_k"]:
            row = ours.loc[(models[record.model], record.k)]
            for label in ["threshold", "known_acceptance", "rejection_macro"]:
                add(f"{models[record.model]} k={record.k} {label}", getattr(record, label), row[label])
    record = pd.read_csv(formal / "rejection_paired_effects.csv").iloc[0]
    a, b = config["comparisons"]["held_out"]
    row = paired[paired.comparison.eq(f"{a} - {b}") & paired.statistic.eq("global") & paired.k.eq(config["primary_k"])
                 & paired.metric.eq("r95")].iloc[0]
    for label in ["mean", "ci_lo", "ci_hi"]:
        add(f"{a} - {b} R95 {label}", record[label], row[label])
    expected = pd.read_csv(formal / "k_sensitivity_per_family.csv")
    expected = expected[expected.k.isin(config["ks"])].assign(space=lambda f: f.model.map(models))
    merged = expected.merge(families[families.statistic.eq("global")], on=["space", "k", "cazy_family"], suffixes=("", "_new"), validate="1:1")
    require(len(merged) == len(expected) == len(families[families.statistic.eq("global")]), "Per-family anchors incomplete")
    require((merged.n == merged.n_new).all(), "Per-family counts differ")
    add("largest per-family R95 error (k=10 and 50)", 0., float((merged.rejection - merged.rejection_new).abs().max()))
    return pd.DataFrame(rows)


def verdicts(config, boundary_effects, silhouette_effects, heldout_effects):
    k, rows = config["primary_k"], []
    names = [f"{a} - {b}" for a, b in config["comparisons"]["boundary"]]
    def combine(results):
        return "supported" if all(v == "supported" for v in results) else "not supported"
    primary = boundary_effects[boundary_effects.k.eq(k) & boundary_effects.subset.eq("full")]
    sources = [(s, m, primary[primary.statistic.eq(s) & primary.metric.eq(m)]) for s in STATISTICS for m in ["auroc", "r95"]]
    sources.append(("silhouette", "median", silhouette_effects))
    for statistic, metric, frame in sources:
        outcomes = []
        for probe in settings.PROBES:
            parts = {n: readouts.verdict(frame[frame.probe.eq(probe) & frame.comparison.eq(n)].to_dict("records")) for n in names}
            outcomes.append(combine(parts.values()))
            rows.append(dict(claim="P2a: L0 above L1 and Original L2", statistic=statistic, metric=metric, scope=probe,
                             verdict=outcomes[-1], detail="; ".join(f"{n}: {v}" for n, v in parts.items())))
        rows.append(dict(claim="P2a: L0 above L1 and Original L2", statistic=statistic, metric=metric, scope="all probes",
                         verdict=combine(outcomes), detail=""))
    primary = heldout_effects[heldout_effects.k.eq(k)]
    for metric in ["r95", "auroc"]:
        frame = primary[primary.metric.eq(metric)]
        a, b = config["comparisons"]["held_out"]
        for statistic in STATISTICS:
            part = frame[frame.comparison.eq(f"{a} - {b}") & frame.statistic.eq(statistic)]
            rows.append(dict(claim=f"P2b: {a} above {b}", statistic=statistic, metric=metric, scope="held-out families",
                             verdict=readouts.verdict(part.to_dict("records")), detail="" if metric == "r95" else "secondary metric"))
        for space in frame[frame.comparison.eq("lof - global")].space.unique():
            part = frame[frame.comparison.eq("lof - global") & frame.space.eq(space)]
            rows.append(dict(claim="P2b: LOF above global", statistic="lof - global", metric=metric, scope=space,
                             verdict=readouts.verdict(part.to_dict("records")), detail="" if metric == "r95" else "secondary metric"))
    return pd.DataFrame(rows)


def run(config):
    git = lambda *a: subprocess.run(["git", "-C", str(settings.REPOSITORY), *a], capture_output=True, text=True, check=True).stdout.strip()
    commit, dirty = git("rev-parse", "HEAD"), bool(git("status", "--porcelain"))
    results = {}
    for system in config["systems"]:
        spaces = {name: Space(config, system, name) for name in config["spaces"]}
        points, paired, statistics = boundary(config, system, spaces)
        silhouette, silhouette_paired = silhouettes(config, system, spaces)
        held_points, held_paired, families = held_out(config, system, spaces)
        results[system] = dict(boundary_points=points, boundary_paired=paired, boundary_lof_minus_global=statistics,
            silhouette_summary=silhouette, silhouette_paired=silhouette_paired, heldout_points=held_points,
            heldout_paired=held_paired, heldout_per_family=families, lof_denominators=denominators(config, system, spaces),
            floor_sensitivity=sensitivity(config, system, spaces),
            anchors=anchors(config, system, spaces, held_points, held_paired, families))
        results[system]["_spaces"] = {n: s.manifest for n, s in spaces.items()}
        print(f"{system}: largest anchor error {results[system]['anchors'].absolute_error.max():.3g}", flush=True)
    join = lambda name: pd.concat([r[name] for r in results.values()], ignore_index=True)
    table = verdicts(config, join("boundary_paired"), join("silhouette_paired"), join("heldout_paired"))
    for system, result in results.items():
        root = settings.output_root(config, system)
        manifests = result.pop("_spaces")
        result["verdicts_both_systems"] = table
        (root / "tables").mkdir(parents=True, exist_ok=True)
        for name, frame in result.items():
            frame.to_csv(root / "tables" / f"{name}.csv", index=False)
        write_json(root / "manifest.json", dict(created=datetime.now(timezone.utc).isoformat(), system=system,
            git_commit=commit, git_dirty=dirty, branch=git("rev-parse", "--abbrev-ref", "HEAD"),
            config={k: v for k, v in config.items() if not k.startswith("_")}, versions=versions(),
            metadata={r: dict(path=str(settings.REPOSITORY / p), sha256=digest(settings.REPOSITORY / p))
                      for r, p in config["systems"][system]["metadata"].items()},
            spaces=manifests, rows={n: len(f) for n, f in result.items()},
            tables={n: digest(root / "tables" / f"{n}.csv") for n in result}))
    print(table.to_string(index=False), flush=True)
