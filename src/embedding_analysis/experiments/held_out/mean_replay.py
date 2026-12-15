"""Rebuild isolation statistics only, reusing the verified Fig. 6 and T009a inputs."""
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import nie, paired_effects, rejection, sensitivity
from .config import load_config
from .data import read_metadata
from .neighbors import aggregate_distances
from .results import Results, statistics_paths, write_manifest
from .validation import (digest, fingerprint, require, source_manifest, stamp_cache,
                         versions, write_json)


def replay(root):
    original = Results(root / "held-out", "statistics")
    pilot = root / "_versions/pilot_t009a_nie_distance_cal/distance_ablation"
    out = root / "_versions/t015_mean_sk_nie"
    audit = out / "artifacts/audit"
    write_json(audit / "status.json", {"status": "running"})
    config = load_config(dict(original.audit("analysis_config.json"), distance_aggregation="mean"))
    require(config["seed"] == 42 and config["rejection_bootstrap_replicates"] == 2000
            and config["rejection_k"] == 10 and config["rejection_ks"] == [1, 3, 5, 10, 20, 50],
            "Unexpected replay settings")
    train_path = root.parents[1] / config["metadata"]["train"]
    require(digest(train_path) == original.audit("input_manifest.json")[config["metadata"]["train"]]["sha256"],
            "Training labels changed")
    train = read_metadata(train_path, config["metadata_columns"])
    for rel in statistics_paths(config):
        if ("centroid" in rel or "parent_" in rel or
                Path(rel).name in ("split_manifest.csv", "excluded_test.csv", "input_manifest.json")):
            (out / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(original.path(rel), out / rel)
            require(digest(out / rel) == original.hashes[rel], rel)
    scores, caches = {}, {}
    for model, spec in config["models"].items():
        if not spec["rejection"]:
            continue
        scores[model] = {}
        for role in ("calibration", "known_evaluation", "held_out"):
            rel = f"artifacts/scores/{model}/knn_{role}.csv.gz"
            cache = pilot / f"artifacts/knn/{model}/full_{role}.npz"
            frame = pd.read_csv(original.path(rel))
            with np.load(cache) as data:
                d, idx = data["distances"], data["indices"]
                np.testing.assert_array_equal(data["ids"], frame.sequence_id)
            require(np.isfinite(d).all() and (d >= 0).all() and (np.diff(d) >= 0).all(), rel)
            np.testing.assert_array_equal(train.sequence_id.to_numpy()[idx],
                                          frame[[f"neighbor_{i+1}" for i in range(d.shape[1])]])
            for k in config["rejection_ks"]:
                np.testing.assert_array_equal(frame[f"score_k{k}"].to_numpy(np.float32), d[:, k-1])
                frame[f"score_k{k}"] = aggregate_distances(d, k, "mean")
            caches[rel] = digest(cache)
            frame.to_csv(out / rel, index=False)
            stamp_cache(out / rel, fingerprint([caches[rel], "mean", config["rejection_ks"]]))
            write_json((out / rel).with_suffix(".validation.json"),
                       dict(cache=str(cache), sha256=caches[rel], ids_and_kth_verified=True))
            scores[model][role] = rejection.primary_scores(frame, 10)
            print(model, role, len(frame), flush=True)
    parent = original.csv("tables/centroid_nae_per_family.csv")
    effects = original.csv("tables/centroid_nae_paired_effects.csv")
    family, points, delta, draws = rejection.calculate(scores, config, out)
    nf, ne = nie.calculate(scores, points, draws, config, out)
    paired_effects.calculate(parent, effects, family, delta, nf, ne, config, out)
    sensitivity.calculate(scores, parent, config, out)
    for key, value in [("analysis_config", config), ("source_manifest", source_manifest()),
                       ("environment", versions()), ("validation", dict(knn=caches, centroid_verified=True))]:
        write_json(audit / f"{key}.json", value)
    write_manifest(out, "statistics", statistics_paths(config))
    write_json(audit / "status.json", dict(status="complete"))


if __name__ == "__main__":
    replay(Path(sys.argv[1]).resolve())
