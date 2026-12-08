"""Post hoc, descriptive: why silhouette and kNN coverage can rank spaces differently.

Not part of any verdict. Uses the 3,145-ID samples and native normalized spaces.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..held_out.data import read_metadata
from ..held_out.neighbors import protein_index
from . import config as settings
from . import scores
from .data import normalized


def run(config, system, threads):
    root, k, rows = settings.output_root(config, system), config["primary_k"], []
    info = config["systems"][system]
    train_ids = read_metadata(settings.REPOSITORY / info["metadata"]["train"], info["metadata_columns"]).sequence_id
    sampling = json.loads((root / "artifacts/boundary_sampling.json").read_text())
    for space, spec in config["spaces"].items():
        paths = {r: Path(config["project_root"]) / p for r, p in settings.dataset_paths(config, system, space).items()}
        train, _ = normalized(paths["train"], train_ids, spec["dimension"])
        index = protein_index(train, threads)
        nearest = scores.train_loo(train, [1], threads, index)[1]
        folder = root / "artifacts/spaces" / spec["route"]
        with np.load(folder / "train_loo.npz") as data:
            np.testing.assert_array_equal(data["ids"], train_ids.to_numpy(str))
            loo = data[f"d{k}"]
        calibration = pd.read_csv(folder / "scores_calibration.csv.gz")[f"d32_k{k}"]
        cut = float(np.quantile(calibration, config["calibration_target"], method="higher"))
        center = train.mean(axis=0, dtype=np.float64)
        for probe in settings.PROBES:
            ids = pd.read_csv(folder / f"scores_{probe}.csv.gz", usecols=["sequence_id"]).sequence_id
            x = normalized(paths[probe], ids, spec["dimension"])[0][pd.Index(ids).get_indexer(sampling[probe]["ids"])]
            found = scores.query_neighbors(train, x, [k], threads, index)
            hits = np.sort(np.bincount(found["indices"].ravel(), minlength=len(train)))[::-1]
            own = x.mean(axis=0, dtype=np.float64)
            side = np.linalg.norm(train - own, axis=1) < np.linalg.norm(train - center, axis=1)
            rank = np.searchsorted(np.sort(loo), loo[found["indices"]]) / len(loo)
            rows.append(dict(system=system, space=space, probe=probe, k=k, threshold=cut,
                train_d1_below_1e6=int((nearest < 1e-6).sum()), train_d1_below_1e3=int((nearest < 1e-3).sum()),
                train_loo_above_threshold=float((loo > cut).mean()), probe_d_median=float(np.median(found["d64"][k])),
                neighbor_loo_percentile_median=float(np.median(rank)), distinct_neighbors=int((hits > 0).sum()),
                neighbors_covering_half=int(np.searchsorted(np.cumsum(hits), hits.sum() / 2) + 1),
                train_nearer_probe_centroid=float(side.mean()), train_nearer_probe_centroid_n=int(side.sum()),
                neighbors_nearer_probe_centroid=float(side[found["indices"]].mean()),
                centroid_distance=float(np.linalg.norm(own - center)),
                probe_spread=float(np.sqrt(((x - own) ** 2).sum(axis=1).mean())),
                train_spread=float(np.sqrt(((train - center) ** 2).sum(axis=1).mean()))))
        print(pd.DataFrame(rows[-3:]).to_string(index=False), flush=True)
    pd.DataFrame(rows).to_csv(root / "tables/posthoc_geometry.csv", index=False)
