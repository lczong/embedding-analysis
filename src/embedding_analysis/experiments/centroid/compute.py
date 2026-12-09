"""Train family centroids in row-L2-normalized native embedding space."""
import pandas as pd
from sklearn.preprocessing import normalize
from ...data import load_embedding, read_metadata
from ...artifacts import write_json
from .metrics import distance_metrics, family_centroids, family_scores, summarize_families


def compute_metrics(cfg, route, path):
    train = load_embedding(cfg, cfg['routes'][route]['datasets']['train'])
    expected = cfg['routes'][route]['dimensions']
    if train.values.shape[1] != expected:
        raise ValueError(f'Expected {expected}d embedding, found {train.values.shape[1]}')
    metadata = read_metadata(cfg, 'train', train.ids)
    C, meta = family_centroids(normalize(train.values), metadata)
    settings = cfg['experiments']['centroid']
    scores = family_scores(C, meta, settings['ks'])
    n_resamples = settings.get('bootstrap', {}).get('n_resamples', 50000)
    seed = cfg.get('seed', 42)
    metrics = pd.concat([summarize_families(scores, n_resamples, seed), distance_metrics(C, meta.class_label)],
                        ignore_index=True)
    metrics.to_csv(path / 'metrics.csv', index=False)
    scores.to_csv(path / 'centroid_nae_by_family.csv', index=False)
    write_json(path / 'bootstrap.json', {
        'method': 'percentile', 'confidence_level': .95, 'pointwise': True,
        'unit': 'query_family', 'n_resamples': n_resamples, 'seed': seed,
        'n_families': len(meta), 'stratified': False, 'graph_refit': False,
        'shared_draws_across_k': True,
    })
    write_json(path / 'space.json', {'space': 'embedding', 'normalization': 'row_l2',
                                    'dimensions': C.shape[1], 'family_filter': 'all', 'k_policy': 'fixed',
                                    'nae': 'nae_v2_attainable_excess', 'candidates': 'all other train families'})
    pd.concat([meta, pd.DataFrame(C, columns=[f'E{i + 1}' for i in range(C.shape[1])])],
              axis=1).to_csv(path / 'centroids.csv', index=False)
