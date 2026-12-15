"""End-to-end analysis: raw data -> scores -> calibrated estimates and intervals."""
from datetime import datetime, timezone
import json
from pathlib import Path
import pandas as pd

from . import centroid_nae, nie, paired_effects, rejection
from .config import load_config
from .results import statistics_paths, write_manifest
from .data import COLUMNS, normalized_embeddings, read_metadata, resolve_input
from .neighbors import aggregate_distances, protein_index, protein_neighbors
from .splits import make_splits
from .validation import cached, digest, fingerprint, require, source_manifest, stamp_cache, versions, write_json


def analyze(config_path, data_root, output):
    config = load_config(config_path)
    output, data_root = Path(output).resolve(), Path(data_root).resolve()
    for folder in ["artifacts/cache", "tables", "artifacts/scores", "artifacts/audit"]:
        (output / folder).mkdir(parents=True, exist_ok=True)
    write_json(output / "artifacts/audit/status.json", {"status": "running"})
    environment, sources = versions(), source_manifest()
    inputs = {}
    def record(relative):
        path = resolve_input(config, data_root, relative)
        print(f"Fingerprinting {relative}", flush=True)
        inputs[relative] = dict(path=str(path), sha256=digest(path), bytes=path.stat().st_size,
                                mtime_ns=path.stat().st_mtime_ns)
        return path

    metadata = {role: read_metadata(record(relative), config.get("metadata_columns")) for role, relative in config["metadata"].items()}
    manifest, roles = make_splits(metadata, config["seed"])
    counts = {**{key: len(frame) for key, frame in metadata.items()},
              **{key: len(frame) for key, frame in roles.items()},
              "known_families": metadata["train"].cazy_family.nunique(),
              "held_out_families": metadata["held_out"].cazy_family.nunique()}
    for key, expected in config.get("expected_counts", {}).items():
        require(counts.get(key) == expected, f"Unexpected {key} count: {counts.get(key)} != {expected}")
    manifest.to_csv(output / "artifacts/audit/split_manifest.csv", index=False)
    manifest[manifest.role.eq("excluded_nonknown_test")].to_csv(output / "artifacts/audit/excluded_test.csv", index=False)
    print(f"Data roles: {counts}", flush=True)
    parents, score_tables, distance_checks = [], {}, []
    for model, spec in config["models"].items():
        arrays, bindings = {}, {}
        for role, relative in spec["embeddings"].items():
            path = record(relative)
            print(f"Loading/normalizing {model}: {role}", flush=True)
            arrays[role], bindings[role] = normalized_embeddings(
                path, metadata[role], spec["dimension"], output / f"artifacts/cache/{model}/{role}.npy",
                inputs[relative]["sha256"], config["csv_chunk_size"])
        print(f"Calculating centroid NAE: {model}", flush=True)
        parents.append(centroid_nae.calculate_model(model, metadata["train"], metadata["held_out"],
                        arrays["train"], arrays["held_out"], config["parent_M"], output))
        if spec["rejection"]:
            score_tables[model] = {}
            index = protein_index(arrays["train"], config["threads"])
            for role in ["calibration", "known_evaluation", "held_out"]:
                source = "held_out" if role == "held_out" else "test"
                meta = roles[role]
                positions = pd.Index(metadata[source].sequence_id).get_indexer(meta.sequence_id)
                require((positions >= 0).all(), "Query ID missing from normalized inputs")
                binding = fingerprint(dict(reference=bindings["train"], queries=bindings[source],
                    metadata=meta[COLUMNS].to_dict("list"), ks=config.get('rejection_ks', [config['rejection_k']]), batch=config["query_batch_size"],
                    aggregation=config["distance_aggregation"], code=sources["neighbors.py"], pipeline=sources["pipeline.py"], faiss=environment["faiss-cpu"]))
                path = output / f"artifacts/scores/{model}/knn_{role}.csv.gz"
                if not cached(path, binding):
                    print(f"Exact protein kNN: {model}, {role}, n={len(meta):,}", flush=True)
                    distances, indices, error = protein_neighbors(index, arrays[source][positions], arrays["train"],
                                                                  max(config.get('rejection_ks', [config['rejection_k']])), config["query_batch_size"])
                    frame = meta[COLUMNS].copy()
                    for k in config.get('rejection_ks', [config['rejection_k']]):
                        frame[f'score_k{k}'] = aggregate_distances(distances, k, config["distance_aggregation"])
                    for rank in range(max(config.get('rejection_ks', [config['rejection_k']]))):
                        frame[f"neighbor_{rank+1}"] = metadata["train"].sequence_id.to_numpy()[indices[:, rank]]
                    frame.to_csv(path, index=False)
                    stamp_cache(path, binding)
                    write_json(path.with_suffix(".validation.json"), dict(max_distance_error=error, sampled_queries=3))
                frame = pd.read_csv(path, float_precision="round_trip" if config["distance_aggregation"] == "mean" else None)
                pd.testing.assert_frame_equal(frame[COLUMNS], meta[COLUMNS].reset_index(drop=True))
                score_tables[model][role] = rejection.primary_scores(frame, config["rejection_k"])
                distance_checks.append(dict(model=model, role=role, **json.loads(path.with_suffix(".validation.json").read_text())))
            del index
        del arrays
    parent_family = pd.concat(parents, ignore_index=True)
    print("Summarizing centroid NAE with paired family bootstrap", flush=True)
    _, parent_effects = centroid_nae.summarize(parent_family, config, output)
    print("Calculating rejection curves and calibration-inclusive intervals", flush=True)
    rejection_family, points, rejection_effects, draws = rejection.calculate(score_tables, config, output)
    nie_family, nie_effects = nie.calculate(score_tables, points, draws, config, output)
    paired_effects.calculate(parent_family, parent_effects, rejection_family, rejection_effects,
                             nie_family, nie_effects, config, output)
    from .sensitivity import calculate
    calculate(score_tables, parent_family, config, output)
    for relative, record in inputs.items():
        stat = Path(record["path"]).stat()
        require(stat.st_size == record["bytes"] and stat.st_mtime_ns == record["mtime_ns"], f"Input changed during analysis: {relative}")
    require(source_manifest() == sources, "Analysis source changed while running")
    write_json(output / "artifacts/audit/analysis_config.json", config)
    write_json(output / "artifacts/audit/input_manifest.json", inputs)
    write_json(output / "artifacts/audit/environment.json", environment)
    write_json(output / "artifacts/audit/source_manifest.json", sources)
    write_manifest(output, "statistics", statistics_paths(config))
    write_json(output / "artifacts/audit/validation.json", dict(status="passed", counts=counts, distance_checks=distance_checks,
        checks=["raw metadata and embeddings have identical unique IDs", "train/test/held-out IDs are disjoint",
                "training and held-out families are disjoint", "hash-based calibration assignment",
                "native row-L2 normalization", "sampled centroid distances and stable ranks verified directly",
                "sampled protein distances verified in float64", "curve area equals independent weighted AUROC",
                "(mean NIE + 1) / 2 equals calibration-versus-held-out AUROC within 1e-12",
                "calibration points lie on their curves", "family counts align across paired metrics",
                "shared bootstrap indices across models", "input size/mtime and package source hashes unchanged"]))
    write_json(output / "artifacts/audit/status.json", dict(status="complete", completed_at=datetime.now(timezone.utc).isoformat()))
    print(points.to_string(index=False), flush=True)
    print(f"Analysis complete: {output}", flush=True)
