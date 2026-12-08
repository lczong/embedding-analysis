"""Full-training local neighborhoods and independently fitted t-SNE / metric MDS."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from sklearn.decomposition import PCA
from sklearn.manifold import MDS, TSNE
from threadpoolctl import threadpool_limits

from .data import normalized_embeddings, read_metadata, resolve_input
from .config import load_config
from .results import write_manifest
from .validation import cached, digest, fingerprint, require, source_manifest, stamp_cache, versions, write_json


def representatives(reference, train):
    vectors, info = [], []
    for family, group in train.groupby('cazy_family', sort=True):
        points = reference[group.index]
        center = points.mean(axis=0, dtype=np.float64).astype(np.float32)
        nearest = int(np.argmin(np.sum((points-center)**2, axis=1)))
        vectors.append(points[nearest])
        info.append(dict(cazy_family=family, cazy_class=group.cazy_class.iloc[0],
                         sequence_id=group.sequence_id.iloc[nearest], n_reference=len(group)))
    return np.asarray(vectors), pd.DataFrame(info)


def select_families(query, reps, info, count):
    distance = np.sqrt(np.maximum(0., 2.-2.*np.asarray(query @ reps.T, dtype=np.float32)))
    return info.assign(mean_distance=distance.mean(axis=0, dtype=np.float64)).sort_values(
        ['mean_distance', 'cazy_family'], kind='stable').head(count).reset_index(drop=True)


def fit_mds(x, heldout, settings):
    d = squareform(pdist(x.astype(float)))
    initial = PCA(n_components=2, svd_solver='full').fit_transform(x.astype(float))
    estimator = MDS(n_components=2, metric=True, n_init=1, max_iter=settings['max_iter'],
                    eps=settings['eps'], dissimilarity='precomputed', random_state=settings['seed'],
                    normalized_stress='auto')
    xy = estimator.fit_transform(d, init=initial)
    fitted = squareform(pdist(xy))
    upper = np.triu(np.ones(d.shape, dtype=bool), 1)
    masks = {'stress1': upper, 'heldout_involving_stress1': upper & (heldout[:,None] | heldout[None,:]),
             'heldout_reference_stress1': upper & (heldout[:,None] != heldout[None,:])}
    diagnostics = {}
    for name, mask in masks.items():
        denominator = np.square(d[mask]).sum()
        require(denominator > 0, 'Degenerate MDS distance matrix')
        diagnostics[name] = float(np.sqrt(np.square(fitted[mask]-d[mask]).sum()/denominator))
    diagnostics.update(n_iter=int(estimator.n_iter_), raw_stress=float(estimator.stress_),
                       reached_max_iter=bool(estimator.n_iter_ >= settings['max_iter']))
    return xy, diagnostics


def analyze_local(config_path, data_root, output):
    config = load_config(config_path)
    output, data_root = Path(output).resolve(), Path(data_root).resolve()
    cfg = config['local']
    require(cfg['reference'] == 'full_train', 'Local reference must be full training set')
    write_json(output/'artifacts/audit/local_status.json', dict(status='running'))
    inputs, input_stats = {}, {}
    sources = source_manifest()
    def source(relative):
        path = resolve_input(config, data_root, relative)
        inputs[relative] = digest(path)
        input_stats[relative] = (path.stat().st_size, path.stat().st_mtime_ns)
        return path
    train = read_metadata(source(config['metadata']['train']), config.get('metadata_columns'))
    held = read_metadata(source(config['metadata']['held_out']), config.get('metadata_columns'))
    require(not set(train.sequence_id) & set(held.sequence_id), 'Overlapping train/held-out IDs')
    require(not set(train.cazy_family) & set(held.cazy_family), 'Overlapping train/held-out families')
    models = [m for m, spec in config['models'].items() if spec['rejection']]
    selections, diagnostics_all, results = [], [], {}
    environment = versions()
    for model in models:
        spec = config['models'][model]
        arrays, bindings = {}, {}
        for role, meta in [('train', train), ('held_out', held)]:
            relative = spec['embeddings'][role]
            arrays[role], bindings[role] = normalized_embeddings(source(relative), meta, spec['dimension'],
                output/f'artifacts/cache/{model}/{role}.npy', inputs[relative], config['csv_chunk_size'])
        reps, info = representatives(arrays['train'], train)
        for case, queries in held.groupby('cazy_family', sort=True):
            selected = select_families(arrays['held_out'][queries.index], reps, info, cfg['family_count'])
            require(len(selected) == cfg['family_count'], 'Too few known families')
            selections.append(selected.assign(model=model, heldout_family=case,
                                              selection_rank=np.arange(1,len(selected)+1)))
            refs = train[train.cazy_family.isin(selected.cazy_family)]
            nodes = pd.concat([refs.assign(node_role='known_reference'),queries.assign(node_role='heldout')],ignore_index=True)
            x = np.concatenate([arrays['train'][refs.index],arrays['held_out'][queries.index]])
            mask = nodes.node_role.eq('heldout').to_numpy()
            for method in ['tsne', 'mds']:
                out = output/'artifacts/local'/method
                out.mkdir(parents=True, exist_ok=True)
                path, diagnostic_path = out/f'{case}.{model}.coordinates.csv', out/f'{case}.{model}.diagnostics.json'
                binding = fingerprint(dict(arrays=bindings, nodes=nodes.to_dict("list"),method=method,
                    settings=cfg[method],reference='full_train',code=digest(__file__),versions={key: environment[key] for key in
                    ['python', 'numpy', 'scipy', 'scikit-learn']}))
                if not (cached(path,binding) and cached(diagnostic_path,binding)):
                    print(f'Local {method}: {model} {case}, {len(nodes)} proteins',flush=True)
                    with threadpool_limits(limits=config['threads']):
                        if method == 'mds':
                            xy, diagnostics = fit_mds(x, mask, cfg[method])
                        else:
                            s = cfg[method]
                            estimator = TSNE(n_components=2,perplexity=min(s['perplexity'],len(x)-1),init='pca',
                                learning_rate='auto',max_iter=s['max_iter'],random_state=s['seed'],
                                method='barnes_hut',metric='euclidean',n_jobs=config['threads'])
                            xy = estimator.fit_transform(x)
                            diagnostics = dict(kl_divergence=float(estimator.kl_divergence_),n_iter=int(estimator.n_iter_))
                    require(np.isfinite(xy).all(),'Nonfinite local coordinates')
                    nodes.assign(x=xy[:,0],y=xy[:,1]).to_csv(path,index=False)
                    write_json(diagnostic_path, diagnostics)
                    stamp_cache(path,binding)
                    stamp_cache(diagnostic_path,binding)
                else:
                    print(f'Reuse {method}: {model} {case}',flush=True)
                saved = pd.read_csv(path)
                pd.testing.assert_frame_equal(saved[nodes.columns], nodes)
                diagnostics = json.loads(diagnostic_path.read_text())
                diagnostics_all.append(dict(model=model,heldout_family=case,method=method,
                    n_reference=len(refs),n_heldout=len(queries),**diagnostics))
                for item in [path,diagnostic_path]:
                    results[str(item.relative_to(output))] = digest(item)
        del arrays
    for relative, expected in input_stats.items():
        stat = (data_root / relative).stat()
        require((stat.st_size, stat.st_mtime_ns) == expected, f'Input changed during local analysis: {relative}')
    require(source_manifest() == sources, 'Local analysis source changed while running')
    folder = output/'tables'
    folder.mkdir(parents=True,exist_ok=True)
    pd.concat(selections,ignore_index=True).to_csv(folder/'local_selected_families.csv',index=False)
    pd.DataFrame(diagnostics_all).to_csv(folder/'local_diagnostics.csv',index=False)
    for name in ['local_selected_families.csv','local_diagnostics.csv']:
        results[f'tables/{name}'] = digest(folder/name)
    write_json(output/'artifacts/audit/local_config.json',cfg)
    write_json(output/'artifacts/audit/local_inputs.json',inputs)
    write_json(output/'artifacts/audit/local_analysis_config.json',config)
    write_json(output/'artifacts/audit/local_source_manifest.json',sources)
    write_json(output/'artifacts/audit/local_environment.json',environment)
    write_manifest(output, 'local', [*results, 'artifacts/audit/local_config.json',
                   'artifacts/audit/local_inputs.json', 'artifacts/audit/local_analysis_config.json',
                   'artifacts/audit/local_source_manifest.json', 'artifacts/audit/local_environment.json'])
    write_json(output/'artifacts/audit/local_status.json',dict(status='complete',reference='full_train',
        n_reference=len(train),families=sorted(held.cazy_family.unique()),panels=len(diagnostics_all)))
