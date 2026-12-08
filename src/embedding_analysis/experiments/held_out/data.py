"""Read raw tabular labels and normalize native embeddings, aligned by sequence ID."""
from pathlib import Path
import numpy as np
import pandas as pd

from .validation import cached, digest, fingerprint, require, stamp_cache

COLUMNS = ["sequence_id", "cazy_class", "cazy_family"]


def resolve_input(config, data_root, relative):
    """Use the repository's declared input boundaries, including allowed data links."""
    from ...config import input_path
    cfg = {'_root': str(data_root),
           'external_embedding_roots': config.get('external_embedding_roots', [])}
    path = input_path(cfg, relative)
    require(path.is_file(), f'Missing raw input: {path}')
    return path


def read_metadata(path, columns=None):
    frame = pd.read_csv(path, sep="\t", dtype=str)
    columns = columns or COLUMNS
    require(set(columns).issubset(frame), f"Missing metadata columns: {path}")
    # Keep the established result schema for backward-compatible caches/tables.
    frame = frame[columns].rename(columns=dict(zip(columns, COLUMNS))).copy()
    require(not frame.isna().any().any(), f"Missing labels: {path}")
    require(frame.sequence_id.is_unique, f"Duplicate metadata IDs: {path}")
    for column in ["cazy_class", "cazy_family"]:
        frame[column] = frame[column].str.replace(r"-new$", "", regex=True)
    require(frame.groupby("cazy_family").cazy_class.nunique().eq(1).all(), "Family has multiple parents")
    return frame.sort_values("sequence_id").reset_index(drop=True)


def normalized_embeddings(path, meta, dimension, cache_path, source_hash, chunk_size=2048):
    binding = fingerprint(dict(source=source_hash, ids=meta.sequence_id.tolist(), dimension=dimension,
                               normalization="float32_row_l2", numpy=np.__version__, code=digest(__file__)))
    cache_path = Path(cache_path)
    if cached(cache_path, binding):
        values = np.load(cache_path, mmap_mode="r", allow_pickle=False)
        require(values.shape == (len(meta), dimension), "Incorrect cached array shape")
        return values, binding
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    values = np.empty((len(meta), dimension), dtype=np.float32)
    expected = pd.Index(meta.sequence_id)
    seen = np.zeros(len(meta), dtype=bool)
    for frame in pd.read_csv(path, header=None, chunksize=chunk_size):
        ids = frame.iloc[:, 0].astype(str)
        positions = expected.get_indexer(ids)
        require(ids.is_unique and (positions >= 0).all(), f"Duplicate or unexpected IDs in {path}")
        require(not seen[positions].any(), f"Repeated IDs across CSV chunks: {path}")
        x = frame.iloc[:, 1:].to_numpy(dtype=np.float32)
        require(x.shape[1] == dimension and np.isfinite(x).all(), f"Invalid embedding values: {path}")
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        require((norms > 0).all(), f"Zero norm embedding: {path}")
        x /= norms
        np.testing.assert_allclose(np.linalg.norm(x, axis=1), 1, atol=1e-6, rtol=0)
        values[positions] = x
        seen[positions] = True
    require(seen.all(), f"Embedding file is missing {int((~seen).sum())} IDs: {path}")
    temporary = cache_path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.save(stream, values, allow_pickle=False)
    temporary.replace(cache_path)
    stamp_cache(cache_path, binding)
    return values, binding
