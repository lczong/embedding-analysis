"""One system x space: normalized arrays, exact neighbors, density scales, PCA100 silhouettes."""
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
import pandas as pd

from ...data import load_embedding, read_ids
from ...reduction import fit_pca
from ..boundary.metrics import target_silhouette
from ..boundary.sampling import boundary_manifest
from ..held_out.data import normalized_embeddings, read_metadata
from ..held_out.neighbors import protein_index
from ..held_out.splits import make_splits
from ..held_out.validation import digest, require, versions, write_json
from . import config as settings
from . import scores


def metadata_roles(config, system):
    info = config["systems"][system]
    metadata = {role: read_metadata(settings.REPOSITORY / path, info["metadata_columns"])
                for role, path in info["metadata"].items()}
    manifest, roles = make_splits(metadata, config["seed"])
    counts = {**{r: len(f) for r, f in metadata.items()},
              **{r: len(roles[r]) for r in ["calibration", "known_evaluation"]},
              "known_families": metadata["train"].cazy_family.nunique(),
              "held_out_families": metadata["held_out"].cazy_family.nunique()}
    for key, value in counts.items():
        require(info["expected_counts"][key] == value, f"Unexpected {system} {key}: {value}")
    return metadata, roles, manifest


def sample(config, system):
    """Official cross-route 3,145-ID sample; run once per system before the space jobs."""
    destination = settings.output_root(config, system) / "artifacts"
    manifest = boundary_manifest(settings.boundary_config(config, system))
    for role, record in manifest.items():
        require(record["common_count"] == config["systems"][system]["expected_counts"][role], f"Unexpected {role} IDs")
        require(record["actual"] == config["boundary"]["target_size"], f"Short {role} sample")
    write_json(destination / "boundary_sampling.json", manifest)
    _, _, split = metadata_roles(config, system)
    split.to_csv(destination / "split_manifest.csv.gz", index=False)
    print({r: {k: v for k, v in m.items() if k != "ids"} for r, m in manifest.items()}, flush=True)


def silhouettes(config, system, space, output):
    cfg = settings.boundary_config(config, system)
    manifest = json.loads((settings.output_root(config, system) / "artifacts/boundary_sampling.json").read_text())
    datasets = cfg["routes"][config["spaces"][space]["route"]]["datasets"]
    train = load_embedding(cfg, datasets["train"])
    pipe, reference = fit_pca(train.values, cfg["preprocessing"]["n_components"], cfg["seed"])
    del train
    frames = []
    for role in settings.PROBES:
        target = load_embedding(cfg, datasets[role]).take(manifest[role]["ids"])
        values = target_silhouette(pipe.transform(target.values).astype(np.float32), reference,
                                   cfg["experiments"]["boundary"]["distance"], cfg["experiments"]["boundary"]["chunk_size"])
        frames.append(pd.DataFrame(dict(sequence_id=target.ids, dataset_role=role, silhouette=values)))
    pd.concat(frames, ignore_index=True).to_csv(output / "silhouette_samples.csv.gz", index=False)
    return float(pipe.named_steps["pca"].explained_variance_ratio_.sum())


def run(config, system, space, threads):
    started = time.time()
    root = settings.output_root(config, system)
    spec = config["spaces"][space]
    output = root / "artifacts/spaces" / spec["route"]
    output.mkdir(parents=True, exist_ok=True)
    (output / "manifest.json").unlink(missing_ok=True)
    cache = root / "cache" / spec["route"]
    metadata, roles, _ = metadata_roles(config, system)
    cfg = settings.boundary_config(config, system)
    declared = {f["source"]: f["sha256"] for f in
                json.loads(Path(config["held_out_inputs"].format(system=system)).read_text())["files"]}
    inputs, arrays, frames = {}, {}, {}
    for role, relative in settings.dataset_paths(config, system, space).items():
        path = Path(config["project_root"]) / relative
        stat, checksum = path.stat(), digest(path)
        if role in ["train", "test", "held_out"] and "held_out_model" in spec:
            require(checksum in declared.values(), f"{space}/{role} differs from the formal held-out input")
        frame = metadata[role] if role in metadata else pd.DataFrame(dict(
            sequence_id=np.sort(read_ids(cfg, dict(format="csv", path=relative)).astype(str))))
        require(len(frame) == config["systems"][system]["expected_counts"][role], f"Unexpected {role} rows")
        inputs[role] = dict(path=str(path), resolved=str(path.resolve()), bytes=stat.st_size,
                            mtime_ns=stat.st_mtime_ns, sha256=checksum, rows=len(frame))
        arrays[role], _ = normalized_embeddings(path, frame, spec["dimension"], cache / f"{role}.npy",
                                                checksum, config["csv_chunk_size"])
        frames[role] = frame
        print(f"[{time.time()-started:.0f}s] loaded {role}: {arrays[role].shape}", flush=True)
    train = np.asarray(arrays["train"])
    ids = set(frames["train"].sequence_id)
    for role in settings.PROBES:
        require(not ids & set(frames[role].sequence_id), f"{role} IDs occur in training")
    index = protein_index(train, threads)
    ks, details = config["ks"], {}
    loo = scores.train_loo(train, ks, threads, index, details=details)
    print(f"[{time.time()-started:.0f}s] train x train complete: {details}", flush=True)
    np.savez_compressed(output / "train_loo.npz", ids=frames["train"].sequence_id.to_numpy(str),
                        **{f"d{k}": loo[k] for k in ks})
    checks = {}
    queries = {r: ("test", roles[r]) for r in ["calibration", "known_evaluation"]}
    queries.update({r: (r, frames[r]) for r in frames if r not in ["train", "test"]})
    for role, (source, frame) in queries.items():
        positions = pd.Index(frames[source].sequence_id).get_indexer(frame.sequence_id)
        require((positions >= 0).all(), "Query ID missing from normalized inputs")
        found = scores.query_neighbors(train, np.asarray(arrays[source][positions]), ks, threads, index,
                                       config["query_batch_size"])
        table = frame[[c for c in ["sequence_id", "cazy_class", "cazy_family"] if c in frame]].reset_index(drop=True)
        for k in ks:
            table[f"d32_k{k}"], table[f"d64_k{k}"] = found["d32"][k], found["d64"][k]
            table[f"scale_k{k}"] = scores.local_scale(found["indices"], loo, k)
        table.to_csv(output / f"scores_{role}.csv.gz", index=False)
        checks[role] = {k: found[k] for k in ["sampled_error", "max_float32_error"]}
        print(f"[{time.time()-started:.0f}s] scored {role}: {checks[role]}", flush=True)
    del arrays, train, index
    explained = silhouettes(config, system, space, output)
    for record in inputs.values():
        stat = Path(record["path"]).stat()
        require(stat.st_size == record["bytes"] and stat.st_mtime_ns == record["mtime_ns"], "Input changed")
    write_json(output / "manifest.json", dict(system=system, space=space, route=spec["route"], inputs=inputs,
        versions=versions(), threads=threads, node=os.uname().nodename, slurm_job=os.environ.get("SLURM_JOB_ID"),
        distance_checks=checks, train_search=details, pca100_explained_variance=explained,
        seconds=time.time()-started))
    shutil.rmtree(cache)
    print(f"[{time.time()-started:.0f}s] complete: {output}", flush=True)
