#!/usr/bin/env python3
"""T009a pilot: NIE distance scalar (A1), train-LOO calibration bias (A2), dual-level NIE (B2).

Reads the formal held-out inputs and normalized caches read-only and writes only to
<outputs>/<system>/_versions/pilot_t009a_nie_distance_cal/{distance_ablation,train_loo_bias,
dual_level_discovery}/ plus manifest.json and slurm-logs/ at that version root.

Steps:
  knn      exact FAISS IndexFlatL2 searches for one space (full train top-50 for calibration,
           known evaluation, held-out and boundary probes; train leave-one-out top-50;
           out-of-family top-50 for calibration and known evaluation)
  analyze  all tables for one system from the saved neighbour distances

Usage:
  python workflows/nie-distance-calibration-pilot.py knn --config configs/cazy_held_out.json \
      --outputs B/embedding-analysis/outputs --data-root B/embedding-analysis --model esm2
  python workflows/nie-distance-calibration-pilot.py analyze --config configs/cazy_held_out.json \
      --outputs B/embedding-analysis/outputs --data-root B/embedding-analysis
"""
import argparse
from datetime import datetime, timezone
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from embedding_analysis.experiments.held_out.validation import require, versions, write_json  # noqa: E402
from embedding_analysis.experiments.nie_pilot import ablation, dual_level, inputs, knn, loo  # noqa: E402
from embedding_analysis.experiments.nie_pilot.scores import KINDS, mean_cosine_distance, scalar  # noqa: E402

K_MAX = 50
PRIMARY_K = 10
ROLES = ablation.ROLES
OOF_ROLES = ("calibration", "known_evaluation")


def git_state():
    def run(*args):
        return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True).stdout.strip()
    return dict(branch=run("rev-parse", "--abbrev-ref", "HEAD"), commit=run("rev-parse", "HEAD"),
                dirty=bool(run("status", "--porcelain", "--untracked-files=no")))


def knn_dir(system, part, model):
    return system.root / part / "artifacts/knn" / model


def save(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp.npz")
    np.savez(temporary, **arrays)
    temporary.replace(path)


def load(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def published_equality(system, model, role, distances, indices, train_ids):
    frame = pd.read_csv(system.formal / f"artifacts/scores/{model}/knn_{role}.csv.gz")
    require(frame.sequence_id.tolist() == system.roles[role].sequence_id.tolist(), "Published row order differs")
    out = {}
    for k in system.analysis["rejection_ks"]:
        published = frame[f"score_k{k}"].to_numpy().astype(np.float32)
        out[f"score_k{k}_bitwise_equal_float32"] = bool(np.array_equal(published, distances[:, k - 1]))
    names = frame[[f"neighbor_{r}" for r in range(1, K_MAX + 1)]].to_numpy()
    out["neighbor_ids_equal_fraction"] = float((names == train_ids[indices]).mean())
    return out


def mean_cos_check(queries, reference, distances, indices, rows):
    worst = 0.
    for k in [1, 3, 5, 10, 20, 50]:
        direct = mean_cosine_distance(queries[rows], reference, indices[rows], k)
        worst = max(worst, float(np.abs(scalar(distances[rows], k, "mean_cos_k") - direct).max()))
    return worst


def step_knn(args):
    started = time.time()
    system = inputs.System(args.config, args.outputs, args.data_root)
    model = args.model
    require(model in system.models, f"Unknown model {model}")
    arrays, cache_records = system.embeddings(model)
    train = arrays["train"]
    train_ids = system.metadata["train"].sequence_id.to_numpy()
    train_families = system.metadata["train"].cazy_family.to_numpy()
    index = knn.protein_index(train, args.threads)
    record = dict(model=model, system=system.system, threads=args.threads, k_max=K_MAX, caches=cache_records,
                  git=git_state(), environment=versions(), full={}, oof={}, probes={})
    for role in ROLES:
        source, positions = system.query_rows(role)
        queries = arrays[source][positions]
        print(f"[{model}] full-train kNN: {role} n={len(queries):,}", flush=True)
        d, i, error = knn.full_search(index, queries, train, K_MAX, system.analysis["query_batch_size"])
        rows = sorted({0, len(queries) // 2, len(queries) - 1})
        record["full"][role] = dict(n=len(queries), max_distance_error=error,
                                    float64_max_error=knn.float64_error(queries, train, d, i),
                                    mean_cos_identity_max_error=mean_cos_check(queries, train, d, i, rows),
                                    **published_equality(system, model, role, d, i, train_ids))
        save(knn_dir(system, "distance_ablation", model) / f"full_{role}.npz", distances=d, indices=i.astype(np.int32),
             ids=system.roles[role].sequence_id.to_numpy().astype(str))
    print(f"[{model}] train leave-one-out kNN n={len(train):,}", flush=True)
    t = time.time()
    d, i, stats, error = knn.loo_search(index, train, K_MAX)
    record["loo"] = dict(stats, max_distance_error=error, seconds=time.time() - t,
                         float64_max_error=knn.float64_error(train, train, d, i))
    save(knn_dir(system, "train_loo_bias", model) / "train_loo.npz", distances=d, indices=i.astype(np.int32),
         ids=train_ids.astype(str))
    del d, i
    for probe, info in (probe_info := inputs.probe_records(
            system.system, model, system.inputs[system.analysis["models"][model]["embeddings"]["train"]]["path"]))["probes"].items():
        print(f"[{model}] probe {probe}: {info['resolved']}", flush=True)
        ids, x, worst = inputs.read_probe(info["resolved"], train.shape[1], system.analysis["csv_chunk_size"])
        expected = inputs.PROBE_COUNTS[system.system][probe]
        require(len(ids) == expected, f"Unexpected {probe} count {len(ids)} != {expected}")
        d, i, error = knn.full_search(index, x, train, K_MAX, system.analysis["query_batch_size"])
        overlap = int(pd.Index(ids).isin(train_ids).sum())
        record["probes"][probe] = dict(info, n=len(ids), normalization_max_error=worst, max_distance_error=error,
                                       float64_max_error=knn.float64_error(x, train, d, i),
                                       ids_overlapping_train=overlap)
        save(knn_dir(system, "dual_level_discovery", model) / f"probe_{probe}.npz", distances=d,
             indices=i.astype(np.int32), ids=ids.astype(str))
    record["space"] = {k: v for k, v in probe_info.items() if k != "probes"}
    del index
    for role in OOF_ROLES:
        source, positions = system.query_rows(role)
        queries = arrays[source][positions]
        print(f"[{model}] out-of-family kNN: {role} n={len(queries):,}", flush=True)
        t = time.time()
        d, i, error = knn.out_of_family_search(train, train_families, queries,
                                               system.roles[role].cazy_family.to_numpy(), K_MAX, args.threads,
                                               system.analysis["query_batch_size"])
        record["oof"][role] = dict(n=len(queries), max_distance_error=error, seconds=time.time() - t,
                                   float64_max_error=knn.float64_error(queries, train, d, i))
        save(knn_dir(system, "dual_level_discovery", model) / f"oof_{role}.npz", distances=d,
             indices=i.astype(np.int32), ids=system.roles[role].sequence_id.to_numpy().astype(str))
    record["seconds"] = time.time() - started
    record["completed_at"] = datetime.now(timezone.utc).isoformat()
    write_json(system.root / "artifacts" / f"knn_{model}.json", record)
    print(json.dumps({k: record[k] for k in ["full", "loo", "oof"]}, indent=1), flush=True)


def write(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return frame


def load_neighbours(system):
    full, loo_d, oof, probes = {}, {}, {}, {}
    for model in system.models:
        full[model] = {}
        for role in ROLES:
            data = load(knn_dir(system, "distance_ablation", model) / f"full_{role}.npz")
            require(data["ids"].tolist() == system.roles[role].sequence_id.tolist(), f"Row order: {model}/{role}")
            full[model][role] = data["distances"]
        data = load(knn_dir(system, "train_loo_bias", model) / "train_loo.npz")
        require(data["ids"].tolist() == system.metadata["train"].sequence_id.tolist(), "Train LOO order")
        loo_d[model] = data["distances"]
        oof[model] = {}
        for role in OOF_ROLES:
            data = load(knn_dir(system, "dual_level_discovery", model) / f"oof_{role}.npz")
            require(data["ids"].tolist() == system.roles[role].sequence_id.tolist(), f"OOF order: {model}/{role}")
            oof[model][role] = data["distances"]
        probes[model] = {}
        for probe in inputs.PROBES[system.system]:
            data = load(knn_dir(system, "dual_level_discovery", model) / f"probe_{probe}.npz")
            probes[model][probe] = (data["ids"], data["distances"])
        for probe in inputs.PROBES[system.system]:
            require(probes[model][probe][0].tolist() == probes[system.models[0]][probe][0].tolist(),
                    f"Probe IDs differ across spaces: {probe}")
    return full, loo_d, oof, probes


def part_a1(system, full, out, replicates, fairness_replicates):
    config, models, comparison = system.analysis, system.models, system.analysis["comparison"]
    summaries, families, paireds, frames_k10 = [], [], [], {}
    for kind in KINDS:
        for k in config["rejection_ks"]:
            print(f"A1 {system.system}: {kind} k={k}", flush=True)
            scores = ablation.score_frames(system.roles, full, kind, k)
            summary, family, paired, draws = ablation.evaluate(scores, models, config, comparison, replicates)
            tag = dict(distance=kind, k=k)
            summaries.append(summary.assign(**tag))
            families.append(family.assign(**tag))
            paireds.append(paired.assign(**tag))
            if k == PRIMARY_K:
                frames_k10[kind] = scores
                rates, thresholds, isolation = draws
                pd.DataFrame({f"{m}__{f}": a[:, j] for f, a in [("rejection", rates), ("threshold", thresholds),
                                                                 ("nie", isolation)] for j, m in enumerate(models)}
                             ).to_csv(out / f"tables/bootstrap_draws_{kind}_k10.csv.gz", index=False)
    summary = write(pd.concat(summaries, ignore_index=True), out / "tables/summary_by_distance_k.csv")
    write(pd.concat(families, ignore_index=True), out / "tables/per_family_by_distance_k.csv")
    paired = write(pd.concat(paireds, ignore_index=True), out / "tables/paired_l1c_minus_direct_by_distance_k.csv")
    s10 = summary[summary.distance.eq("s_k") & summary.k.eq(PRIMARY_K)]
    p10 = paired[paired.distance.eq("s_k") & paired.k.eq(PRIMARY_K)]
    anchor = ablation.anchor(s10, p10, system.formal / "tables")
    k_anchor = ablation.k_anchor(summary, system.formal / "tables")
    write(pd.concat([anchor, k_anchor], ignore_index=True), out / "tables/anchor_s10_vs_published.csv")
    anchor_max = float(anchor.abs_diff.max())
    k_metric = k_anchor[~k_anchor.table.str.contains("threshold")]
    checks = dict(anchor_max_abs_diff=anchor_max, anchor_pass=anchor_max < 1e-12,
                  k_anchor_max_abs_diff=float(k_metric.abs_diff.max()),
                  k_anchor_pass=float(k_metric.abs_diff.max()) < 1e-12,
                  k_threshold_max_abs_diff_float32_repr=float(k_anchor[k_anchor.column.eq("threshold")].abs_diff.max()),
                  identity_max_error=float(summary.identity_error.max()),
                  identity_pass=float(summary.identity_error.max()) < 1e-12,
                  rank_threshold_mismatches=int(summary.n_rank_threshold_mismatches.sum()))
    # Primary k summary in a compact layout.
    primary = summary[summary.k.eq(PRIMARY_K)].merge(
        paired[paired.k.eq(PRIMARY_K)].pivot(index="distance", columns="metric", values=["mean", "ci_lo", "ci_hi"])
        .pipe(lambda t: t.set_axis([f"l1c_minus_direct_{m}_{s}" for s, m in t.columns], axis=1)).reset_index(),
        on="distance")
    write(primary, out / "tables/summary_k10.csv")
    # GH161 sensitivity (CAZy only).
    if system.system == "cazy":
        rows, fams = [], []
        for kind, scores in frames_k10.items():
            for label, chosen in [("all_21", scores), ("without_GH161", ablation.without_family(scores, "GH161"))]:
                summary_g, family_g, paired_g, _ = ablation.evaluate(chosen, models, config, comparison, replicates)
                for _, r in paired_g.iterrows():
                    rows.append(dict(distance=kind, k=PRIMARY_K, families=label, interval="calibration_inclusive",
                                     replicates=replicates, **r.to_dict()))
                for _, r in summary_g.iterrows():
                    rows.append(dict(distance=kind, k=PRIMARY_K, families=label, interval="calibration_inclusive",
                                     replicates=replicates, metric="nie", model=r.model, baseline="",
                                     mean=r.nie_mean, ci_lo=r.nie_ci_lo, ci_hi=r.nie_ci_hi))
                    rows.append(dict(distance=kind, k=PRIMARY_K, families=label, interval="calibration_inclusive",
                                     replicates=replicates, metric="rejection95", model=r.model, baseline="",
                                     mean=r.rejection95, ci_lo=r.rejection95_ci_lo, ci_hi=r.rejection95_ci_hi))
                for _, r in ablation.family_only_effects(family_g, models, comparison).iterrows():
                    rows.append(dict(distance=kind, k=PRIMARY_K, families=label, **r.to_dict()))
                if label == "all_21":
                    fams.append(family_g.assign(distance=kind))
        write(pd.DataFrame(rows), out / "tables/gh161_sensitivity.csv")
        fam = pd.concat(fams, ignore_index=True)
        wide = fam.pivot_table(index=["cazy_class", "cazy_family", "n", "model"], columns="distance",
                               values=["nie", "rejection"]).reset_index()
        wide.columns = ["_".join(c for c in col if c) for col in wide.columns]
        for metric in ["nie", "rejection"]:
            for kind in ["mean_s_k", "mean_cos_k"]:
                wide[f"delta_{metric}_{kind}_minus_s_k"] = wide[f"{metric}_{kind}"] - wide[f"{metric}_s_k"]
        write(wide, out / "tables/per_family_k10_distance_change.csv")
    # Small-known-family fairness audit.
    print(f"A1 {system.system}: fairness audit", flush=True)
    point, paired_f, per_family = ablation.fairness(system.roles, system.metadata["train"], frames_k10, models,
                                                    config, fairness_replicates, config["seed"])
    write(point, out / "tables/fairness_known_eval_by_train_family_size_k10.csv")
    write(paired_f, out / "tables/fairness_paired_vs_s10.csv")
    write(per_family, out / "tables/fairness_known_eval_per_family_k10.csv")
    grid = []
    for k in config["rejection_ks"]:
        by_kind = {kind: ablation.score_frames(system.roles, full, kind, k) for kind in KINDS}
        grid.append(ablation.fairness_points(system.roles, system.metadata["train"], by_kind, models, config).assign(k=k))
    write(pd.concat(grid, ignore_index=True), out / "tables/fairness_known_eval_k_grid.csv")
    return checks


def part_a2(system, full, loo_d, out):
    config, models = system.analysis, system.models
    points, paireds, quants = [], [], []
    for kind in KINDS:
        for k in config["rejection_ks"]:
            scores = ablation.score_frames(system.roles, full, kind, k)
            backgrounds = {m: {"known_calibration": scores[m]["calibration"].score.to_numpy(),
                               "train_loo": scalar(loo_d[m], k, kind)} for m in models}
            p, q = loo.diagnose(backgrounds, scores, models, config["comparison"], config["calibration_target"])
            points.append(p.assign(distance=kind, k=k))
            paireds.append(q.assign(distance=kind, k=k))
            quants.append(loo.quantiles(backgrounds, scores, models).assign(distance=kind, k=k))
    points = write(pd.concat(points, ignore_index=True), out / "tables/loo_operating_points.csv")
    write(pd.concat(paireds, ignore_index=True), out / "tables/loo_paired_l1c_minus_direct.csv")
    write(pd.concat(quants, ignore_index=True), out / "tables/loo_score_quantiles.csv")
    stats = []
    for model in models:
        record = json.loads((system.root / "artifacts" / f"knn_{model}.json").read_text())
        stats.append(dict(model=model, **record["loo"]))
    write(pd.DataFrame(stats), out / "tables/loo_self_exclusion.csv")
    return dict(identity_max_error=float(points.identity_error.max()))


def part_b2(system, full, oof, probes, out):
    config = system.analysis
    target = config["calibration_target"]
    tables = {name: [] for name in ["thresholds", "sets", "separation", "quadrants", "families", "proteins"]}
    for model in system.models:
        for kind in ["s_k", "mean_s_k"]:
            bg_family = scalar(full[model]["calibration"], PRIMARY_K, kind)
            bg_class = scalar(oof[model]["calibration"], PRIMARY_K, kind)
            known_oof = scalar(oof[model]["known_evaluation"], PRIMARY_K, kind)
            sets = {"held_out": system.roles["held_out"].assign(score=scalar(full[model]["held_out"], PRIMARY_K, kind)),
                    "known_evaluation": system.roles["known_evaluation"].assign(
                        score=scalar(full[model]["known_evaluation"], PRIMARY_K, kind))}
            for probe, (ids, d) in probes[model].items():
                sets[probe] = pd.DataFrame(dict(sequence_id=ids, score=scalar(d, PRIMARY_K, kind)))
            result = dual_level.analyze(model, kind, bg_family, bg_class, known_oof, sets, target)
            tables["thresholds"].append(pd.DataFrame([result[0]]))
            for name, frame in zip(["sets", "separation", "quadrants", "families", "proteins"], result[1:]):
                tables[name].append(frame)
    names = dict(thresholds="dual_level_thresholds.csv", sets="dual_level_set_distributions.csv",
                 separation="dual_level_separation_vs_held_out.csv", quadrants="dual_level_quadrants.csv",
                 families="dual_level_held_out_per_family.csv", proteins="dual_level_per_protein.csv.gz")
    for key, name in names.items():
        write(pd.concat(tables[key], ignore_index=True), out / "tables" / name)


def step_analyze(args):
    started = time.time()
    system = inputs.System(args.config, args.outputs, args.data_root)
    raw = system.rehash_inputs() if not args.skip_rehash else None
    full, loo_d, oof, probes = load_neighbours(system)
    knn_records = {m: json.loads((system.root / "artifacts" / f"knn_{m}.json").read_text()) for m in system.models}
    outs = {part: system.root / part for part in inputs.PARTS}
    for path in outs.values():
        (path / "tables").mkdir(parents=True, exist_ok=True)
    a1 = part_a1(system, full, outs["distance_ablation"], args.replicates, args.fairness_replicates)
    print("A1 checks:", a1, flush=True)
    a2 = part_a2(system, full, loo_d, outs["train_loo_bias"])
    part_b2(system, full, oof, probes, outs["dual_level_discovery"])
    probe_manifest = {m: dict(knn_records[m]["space"], probes=knn_records[m]["probes"]) for m in system.models}
    manifest = dict(
        task="T009a", version=inputs.VERSION, system=system.system, config=str(args.config),
        formal_source=str(system.formal), formal_written=False, git=git_state(), environment=versions(),
        parts=list(inputs.PARTS), k_grid=system.analysis["rejection_ks"], primary_k=PRIMARY_K,
        distances=list(KINDS), calibration_target=system.analysis["calibration_target"],
        quantile_method=system.analysis["quantile_method"],
        bootstrap=dict(calibration_inclusive=args.replicates, seed=system.analysis["seed"],
                       fairness=args.fairness_replicates, family_only=50000),
        counts={**{r: len(f) for r, f in system.roles.items()}, "train": len(system.metadata["train"])},
        raw_inputs_rehashed=raw, held_out_inputs_registry=str(Path(args.data_root) / f"data/{system.system}/held_out_inputs_20261202.json"),
        normalized_caches={m: knn_records[m]["caches"] for m in system.models},
        knn_checks={m: dict(full=knn_records[m]["full"], loo=knn_records[m]["loo"], oof=knn_records[m]["oof"],
                            git=knn_records[m]["git"]) for m in system.models},
        boundary_probes=probe_manifest,
        probe_note=("Peptidase non_target = non-peptidase-test_protein (paper configuration); the registry's "
                    "preferred test/negative export non-peptidase-protein_test is NOT used.")
        if system.system == "peptidase" else "CAZy non_target = registry negative/test (non-cazy_test).",
        checks=dict(a1=a1, a2=a2), seconds=time.time() - started,
        completed_at=datetime.now(timezone.utc).isoformat())
    write_json(system.root / "manifest.json", manifest)
    write_json(outs["dual_level_discovery"] / "manifest.json",
               dict(task="T009a", part="dual_level_discovery", system=system.system, boundary_probes=probe_manifest,
                    probe_note=manifest["probe_note"]))
    print(json.dumps(manifest["checks"], indent=1), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["knn", "analyze"])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--outputs", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True,
                        help="Repository holding data/<system>/held_out_inputs_20261202.json")
    parser.add_argument("--model")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--replicates", type=int, default=2000)
    parser.add_argument("--fairness-replicates", type=int, default=2000)
    parser.add_argument("--skip-rehash", action="store_true")
    args = parser.parse_args(argv)
    if args.step == "knn":
        require(args.model is not None, "--model is required for knn")
        step_knn(args)
    else:
        step_analyze(args)


if __name__ == "__main__":
    main()
