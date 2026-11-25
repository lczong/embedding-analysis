"""Train family centroids in row-L2-normalized native embedding space."""
import pandas as pd
from sklearn.preprocessing import normalize
from ...data import load_embedding, read_metadata
from ...artifacts import write_json
from .metrics import family_centroids, centroid_metrics, bootstrap_purity


def compute_metrics(cfg, route, path):
    train = load_embedding(cfg, cfg['routes'][route]['datasets']['train'])
    expected = cfg['routes'][route]['dimensions']
    if train.values.shape[1] != expected:
        raise ValueError(f'Expected {expected}d embedding, found {train.values.shape[1]}')
    metadata = read_metadata(cfg, 'train', train.ids)
    C, meta = family_centroids(normalize(train.values), metadata)
    metrics, details = centroid_metrics(C, meta.class_label.to_numpy(),
                                        cfg['experiments']['centroid']['ks'], return_details=True)
    bootstrap = cfg['experiments']['centroid'].get('bootstrap', {})
    n_resamples = bootstrap.get('n_resamples', 2000)
    seed = cfg.get('seed', 42)
    intervals = bootstrap_purity(details, n_resamples=n_resamples, seed=seed)
    metrics = metrics.merge(intervals, on='k', how='left', validate='many_to_one')
    metrics.to_csv(path / 'metrics.csv', index=False)
    write_json(path / 'bootstrap.json', {
        'method': 'percentile', 'confidence_level': .95, 'pointwise': True,
        'unit': 'query_family', 'n_resamples': n_resamples, 'seed': seed,
        'n_families': len(meta), 'stratified': False, 'graph_refit': False,
        'shared_draws_across_k': True,
    })
    details['family_label'] = meta.family_label.to_numpy()[details.family_index.to_numpy()]
    details.to_csv(path / 'purity_by_family.csv', index=False)
    write_json(path / 'space.json', {'space': 'embedding', 'normalization': 'row_l2',
                                    'dimensions': C.shape[1], 'family_filter': 'all', 'k_policy': 'fixed'})
    pd.concat([meta, pd.DataFrame(C, columns=[f'E{i + 1}' for i in range(C.shape[1])])],
              axis=1).to_csv(path / 'centroids.csv', index=False)
