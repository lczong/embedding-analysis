"""Compare the mean-distance replay with the published and pilot statistics."""
import json
import sys
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd

from .arrow_plot import direction
from .data import read_metadata
from .results import Results
from .survival import curves
from .validation import digest, require, write_json


def compare(old, new):
    joined = old.join(new, lsuffix="_kth", rsuffix="_mean", validate="one_to_one")
    require(old.index.equals(new.index), "Mismatched keys")
    for key in old.select_dtypes("number"):
        joined[key + "_change"] = new[key] - old[key]
    return joined


def check(root):
    out = root / "_versions/t015_mean_sk_nie"
    arrows = out.with_name(out.name + "_arrow_direction")
    pilot = root / "_versions/pilot_t009a_nie_distance_cal/distance_ablation/tables"
    tables = out / "tables"
    result = Results(out, "statistics")
    for rel in result.hashes:
        result.path(rel)
    config = result.audit("analysis_config.json")
    anchor = pd.read_csv(pilot / "summary_k10.csv").query("distance == 'mean_s_k'").set_index("model")
    summary = result.csv("tables/nie_summary.csv").set_index("model")
    errors = [(summary - anchor.loc[summary.index, summary.columns]).abs().max().max()]
    for metric in ("nie", "rejection"):
        delta = result.csv(f"tables/{metric}_paired_effects.csv").iloc[0]
        prefix = "l1c_minus_direct_" + ("nie" if metric == "nie" else "rejection95")
        for name in ("mean", "ci_lo", "ci_hi"):
            errors.append(abs(delta[name] - anchor[prefix + "_" + name].iloc[0]))
    require(len(summary) == 3 and max(errors) < 1e-12 and (summary.identity_error < 1e-12).all()
            and (summary.n_rank_threshold_mismatches == 0).all(), str(errors))
    proteins = result.csv("tables/nie_per_protein.csv.gz")
    surv = curves(proteins)
    surv.to_csv(tables / "nie_survival_curves.csv.gz", index=False)
    checks = {}
    for model, row in summary.iterrows():
        frame = surv[surv.model == model]
        held = frame.query("role == 'held_out' and weighting == 'family'")
        area = np.diff(held.threshold) @ held.survival.to_numpy()[1:] / 2
        rate = held[held.threshold == .9].survival.item()
        known = frame.query("role == 'known_evaluation' and weighting == 'protein' and threshold == .9")
        checks[model] = dict(area_error=abs(area - row.auroc_calibration_vs_held_out),
                             r95_error=abs(rate - row.rejection95), known_tail=known.survival.item(),
                             identity_error=row.identity_error,
                             n_rank_threshold_mismatches=int(row.n_rank_threshold_mismatches))
        require(max(checks[model]["area_error"], checks[model]["r95_error"]) < 1e-12, model)
    train = read_metadata(root.parents[1] / config["metadata"]["train"], config["metadata_columns"])
    known = proteins.query("role == 'known_evaluation'").copy()
    sizes = known.cazy_family.map(train.cazy_family.value_counts())
    require(sizes.notna().all(), "Unmapped known family")
    known["size_bin"] = pd.cut(sizes, [0, 5, 10, 20, 50, np.inf],
                               labels=["<=5", "6-10", "11-20", "21-50", ">50"])
    known["accepted"] = ~known.rejected
    fair = known.groupby(["model", "size_bin"], observed=False).agg(
        n_proteins=("NIE", "size"), n_families=("cazy_family", "nunique"),
        acceptance=("accepted", "mean"), nie_median=("NIE", "median"))
    fair.to_csv(tables / "fairness_known_eval_by_train_family_size_k10.csv")
    old = Results(root / "held-out", "statistics")
    totals, families = [], []
    for source in (old, result):
        paired = source.csv("tables/paired_family_effects.csv").set_index("cazy_family")
        rho = paired.delta_centroid_nae.corr(paired.delta_rejection, method="spearman")
        paired["direction"] = direction(paired)
        print(root.name, rho, paired.direction.value_counts().to_dict())
        totals.append(source.csv("tables/nie_summary.csv").set_index("model").assign(spearman=rho))
        keys = ["model", "cazy_family", "cazy_class", "n"]
        family = source.csv("tables/nie_per_family.csv").merge(
            source.csv("tables/rejection_per_family.csv"), on=keys, validate="one_to_one")
        families.append(family.join(paired[["delta_centroid_nae", "delta_rejection", "delta_nie",
                                           "direction"]], on="cazy_family").set_index(keys).sort_index())
    compare(*totals).to_csv(tables / "diff_vs_sk_summary.csv")
    changes = compare(*families)
    changes.to_csv(tables / "diff_vs_sk_per_family.csv")
    print(changes[changes.direction_mean != changes.direction_kth][["direction_kth", "direction_mean"]])
    figs = []
    for folder in (out, arrows):
        for audit in (folder / "artifacts/audit").glob("*figure_manifest.json"):
            for item in json.loads(audit.read_text())["outputs"]:
                require(not item.get("overlapping_labels") and not item.get("labels_on_arrows"), str(item))
                png = folder / item["path"]
                require(digest(png) == item["sha256"], str(png))
                for ext in ("pdf", "svg"):
                    require(digest(png.with_suffix("." + ext)) == item["vector_sha256"][ext], str(png))
                figs.append(png)
    for stem in ("acceptance_rejection", "nie_survival", "nie_survival_dual_axis"):
        for view in ("full", "zoom"):
            require(out / "figures" / f"{stem}_{view}.png" in figs, stem)
    manifest = dict(system=root.name, distance_aggregation="mean", k=10, seed=42, bootstrap=2000,
                    t009a_max_error=float(max(errors)), checks=checks, figures=len(figs),
                    formats=["png", "svg", "pdf"], statistics=result.hashes,
                    reference_sha256=digest(pilot / "summary_k10.csv"),
                    extra_tables={p.name: digest(p) for p in tables.glob("*.csv*")})
    write_json(out / "manifest.json", manifest)
    print(len(figs), max(errors), checks)
    return out, arrows


def package(base):
    folders = [check(base / system) for system in ("cazy", "peptidase")]
    path = base / "handoff/t015_fig6_mean_sk_nie_review_20261216.zip"
    path.parent.mkdir(exist_ok=True)
    with ZipFile(path, "w", ZIP_DEFLATED) as archive:
        for pair in folders:
            for folder in pair:
                for p in sorted(folder.rglob("*")):
                    rel = p.relative_to(folder)
                    if p.is_file() and (rel.parts[0] in ("tables", "figures", "manifest.json")
                                        or p.name.endswith("figure_manifest.json")):
                        archive.write(p, p.relative_to(base))
    with ZipFile(path) as archive:
        require(archive.testzip() is None, "ZIP CRC failed")
    path.with_suffix(".zip.sha256").write_text(f"{digest(path)}  {path.name}\n")


if __name__ == "__main__":
    package(Path(sys.argv[1]).resolve())
