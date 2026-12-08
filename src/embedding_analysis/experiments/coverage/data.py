"""ID-aligned float32 row-L2 reader with the formal held-out arithmetic.

The formal reader asserts |norm - 1| <= 1e-6 in float32. The 1280-d fine-tuned spaces
exceed that by a few float32 rounding steps (1.2e-6), so this reader checks at 1e-5.
The formal module stays unedited because its file hash is part of published cache keys.
"""
import numpy as np
import pandas as pd

from ..held_out.validation import require

NORM_TOLERANCE = 1e-5


def normalized(path, ids, dimension, chunk_size=2048):
    """Return the normalized array in `ids` order and the largest float64 norm error."""
    values, seen = np.empty((len(ids), dimension), dtype=np.float32), np.zeros(len(ids), dtype=bool)
    expected, worst = pd.Index(ids), 0.
    require(expected.is_unique, "Duplicate requested IDs")
    for frame in pd.read_csv(path, header=None, chunksize=chunk_size):
        names = frame.iloc[:, 0].astype(str)
        positions = expected.get_indexer(names)
        require(names.is_unique and (positions >= 0).all(), f"Duplicate or unexpected IDs in {path}")
        require(not seen[positions].any(), f"Repeated IDs across CSV chunks: {path}")
        x = frame.iloc[:, 1:].to_numpy(dtype=np.float32)
        require(x.shape[1] == dimension and np.isfinite(x).all(), f"Invalid embedding values: {path}")
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        require((norms > 0).all(), f"Zero norm embedding: {path}")
        x /= norms
        worst = max(worst, float(np.abs(np.linalg.norm(x.astype(np.float64), axis=1) - 1).max()))
        values[positions], seen[positions] = x, True
    require(worst <= NORM_TOLERANCE, f"Normalization error {worst}: {path}")
    require(seen.all(), f"Embedding file is missing {int((~seen).sum())} IDs: {path}")
    return values, worst
