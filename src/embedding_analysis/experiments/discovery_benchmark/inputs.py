"""Read-only access to the formal held-out inputs, normalized caches and boundary probes.

Every embedding used here is bound to a registered SHA256: the formal normalized caches are
accepted only if their stored binding (source SHA256, IDs, dimension, normalization, numpy,
reader source hash) is reproduced and their own SHA256 matches the stamp. Probe files are
resolved from the T009a manifest and checked against its SHA256.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..held_out import data as formal_data
from ..held_out.config import repository_analysis
from ..held_out.data import read_metadata
from ..held_out.splits import make_splits
from ..held_out.validation import digest, fingerprint, require
from ...config import load_config

PROBE_COUNTS = {"cazy": {"non_target": 23421, "shuffled": 26409, "disprot": 3145},
                "peptidase": {"non_target": 11081, "shuffled": 19549, "disprot": 3145}}
NORM_TOLERANCE = 1e-5
ROLES = ("calibration", "known_evaluation", "held_out")


class System:
    """Formal configuration, metadata, deterministic roles and input fingerprints of one system."""

    def __init__(self, config_path, outputs, data_root):
        self.config_path = Path(config_path)
        cfg = load_config(self.config_path)
        self.system = cfg["system"]
        self.analysis = repository_analysis(cfg)
        self.formal = Path(outputs) / self.system / "held-out"
        self.data_root = Path(data_root)
        self.inputs = json.loads((self.formal / "artifacts/audit/input_manifest.json").read_text())
        registry = json.loads((self.data_root / f"data/{self.system}/held_out_inputs_20261202.json").read_text())
        self.registry = {item["path"]: item for item in registry["files"]}
        for relative, record in self.inputs.items():
            require(relative in self.registry, f"Input missing from registry: {relative}")
            require(record["sha256"] == self.registry[relative]["sha256"], f"Registry SHA256 differs: {relative}")
            require(record["bytes"] == self.registry[relative]["bytes"], f"Registry size differs: {relative}")
        columns = self.analysis["metadata_columns"]
        self.metadata = {role: read_metadata(self._input(relative), columns)
                         for role, relative in self.analysis["metadata"].items()}
        for role, relative in self.analysis["metadata"].items():
            require(digest(self._input(relative)) == self.registry[relative]["sha256"], f"Metadata SHA256: {relative}")
        _, self.roles = make_splits(self.metadata, self.analysis["seed"])
        published = pd.read_csv(self.formal / "artifacts/audit/split_manifest.csv", dtype=str)
        for role in ROLES:
            ids = published.loc[published.role.eq(role), "sequence_id"].sort_values().tolist()
            require(ids == self.roles[role].sequence_id.tolist(), f"Split differs from published: {role}")
        for key, expected in self.analysis.get("expected_counts", {}).items():
            count = {**{k: len(v) for k, v in self.metadata.items()}, **{k: len(v) for k, v in self.roles.items()},
                     "known_families": self.metadata["train"].cazy_family.nunique(),
                     "held_out_families": self.metadata["held_out"].cazy_family.nunique()}.get(key)
            require(count == expected, f"Unexpected {key}: {count} != {expected}")
        self.models = [m for m, spec in self.analysis["models"].items() if spec["rejection"]]
        require(self.models == ["esm2", "direct_nca", "l1_conditioned_nca"], f"Unexpected held-out models: {self.models}")

    def _input(self, relative):
        path = Path(self.inputs[relative]["path"])
        require(path.is_file(), f"Missing input: {path}")
        return path

    def embeddings(self, model):
        """Formal normalized caches for train, test and held-out, verified against their stamps."""
        spec = self.analysis["models"][model]
        arrays, records = {}, {}
        for role, relative in spec["embeddings"].items():
            cache = self.formal / f"artifacts/cache/{model}/{role}.npy"
            stamp = json.loads(cache.with_suffix(".npy.json").read_text())
            binding = fingerprint(dict(source=self.inputs[relative]["sha256"],
                                       ids=self.metadata[role].sequence_id.tolist(),
                                       dimension=spec["dimension"], normalization="float32_row_l2",
                                       numpy=np.__version__, code=digest(formal_data.__file__)))
            require(binding == stamp["binding"], f"Normalized cache binding differs: {cache}")
            sha = digest(cache)
            require(sha == stamp["sha256"], f"Normalized cache content differs: {cache}")
            values = np.load(cache, allow_pickle=False)
            require(values.shape == (len(self.metadata[role]), spec["dimension"]) and values.dtype == np.float32,
                    f"Unexpected cache shape: {cache}")
            arrays[role] = values
            records[role] = dict(cache=str(cache), cache_sha256=sha, source=relative,
                                 source_sha256=self.inputs[relative]["sha256"])
        return arrays, records

    def query_rows(self, role):
        source = "held_out" if role == "held_out" else "test"
        positions = pd.Index(self.metadata[source].sequence_id).get_indexer(self.roles[role].sequence_id)
        require((positions >= 0).all(), f"Query IDs missing: {role}")
        return source, positions


def read_probe(path, dimension, chunk_size=2048):
    """IDs in file order and float32 row-L2 vectors; formal arithmetic, tolerance 1e-5."""
    ids, blocks, worst = [], [], 0.
    for frame in pd.read_csv(path, header=None, chunksize=chunk_size):
        x = frame.iloc[:, 1:].to_numpy(dtype=np.float32)
        require(x.shape[1] == dimension and np.isfinite(x).all(), f"Invalid embedding values: {path}")
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        require((norms > 0).all(), f"Zero norm embedding: {path}")
        x /= norms
        worst = max(worst, float(np.abs(np.linalg.norm(x.astype(np.float64), axis=1) - 1).max()))
        ids.extend(frame.iloc[:, 0].astype(str))
        blocks.append(x)
    require(worst <= NORM_TOLERANCE, f"Normalization error {worst}: {path}")
    require(pd.Index(ids).is_unique, f"Duplicate probe IDs: {path}")
    return np.asarray(ids, dtype=object), np.vstack(blocks), worst
