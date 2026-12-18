"""Boundary metrics with an explicit, immutable sampling order."""
import pandas as pd

from .metrics import target_silhouette


def frozen_samples(reference, transform, load_role, sampling, *, count=3145, chunk_size=512):
    frames = []
    for role in ('ood', 'shuffled', 'idr'):
        ids = sampling[role]['ids']
        if len(ids) != count or len(set(ids)) != count:
            raise ValueError(f'{role} requires {count} distinct locked IDs')
        target = load_role(role).take(ids)
        scores = target_silhouette(transform(target.values), reference, chunk_size=chunk_size)
        frames.append(pd.DataFrame(dict(sequence_id=target.ids, dataset_role=role, silhouette=scores)))
    return pd.concat(frames, ignore_index=True)
