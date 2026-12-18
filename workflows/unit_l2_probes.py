"""Assemble locked P2 and P3 exports, then run production probe modules."""
import numpy as np
import pandas as pd

from embedding_analysis.data import load_embedding
from embedding_analysis.experiments.boundary.frozen import frozen_samples
from embedding_analysis.experiments.multilabel.control import scores_with_controls
from embedding_analysis.experiments.probe_space import fit_space


def labels(file, system, ids):
    frame = pd.read_csv(file, sep='\t', dtype=str, keep_default_na=False)
    by_id = frame.set_index('sequence_id', verify_integrity=True)[system+'_class']
    values = by_id.loc[ids].map(lambda s: '|'.join(sorted(set(s.split('|'))))).to_numpy()
    if '' in values:
        raise ValueError('Empty class label')
    return values


def probes(system, route, source, dest, verify, modes=('unit_l2', 'pca100')):
    p2 = source / f'outputs/{system}/_versions/pilot_20261208_p2/artifacts'
    space = p2 / 'spaces' / route
    p3 = source.parent / f'NAE/results/diagnostics/pilot_20261208_p3/{system}/bas/{route}'
    sampling = verify.read(p2 / 'boundary_sampling.json')
    inputs = verify.read(space / 'manifest.json')['inputs']
    config = verify.read(p3 / 'run_manifest.json')['config']
    datasets = config['routes'][route]['datasets']
    if inputs['train']['path'] != datasets['train']['path']:
        raise ValueError('P2/P3 reference mismatch')
    if system == 'peptidase' and not inputs['ood']['path'].endswith(
            '/probes/non-peptidase-test_protein.embeddings.csv'):
        raise ValueError('Incorrect Peptidase OOD source')

    def load(role):
        info = datasets[role] if role == 'multi' else inputs[role]
        path = verify(info['path'])
        if role != 'multi' and verify.inputs[str(path)]['sha256'] != info['sha256']:
            raise ValueError(f'P2 checksum mismatch: {role}')
        return load_embedding({'_root': '/'}, {'format': 'csv', 'path': str(path)})

    train, multi, test = load('train'), load('multi'), load('test')
    y = labels(verify(config['metadata']['files']['train']), system, train.ids)
    groups = labels(verify(config['metadata']['files']['multi']), system, multi.ids)
    test_labels = next((source/'data'/system/'metadata').glob('*test.labels.tsv'))
    truth = labels(verify(test_labels), system, test.ids)
    old_b = pd.read_csv(verify(space/'silhouette_samples.csv.gz'), float_precision='round_trip')
    old_c = pd.read_csv(verify(p3/'scores.csv'), float_precision='round_trip').set_index(
        'sequence_id', verify_integrity=True).loc[multi.ids]
    np.testing.assert_array_equal(groups, old_c.class_label)
    result = dict(train=len(y), test=len(truth), multi=len(groups), ood=inputs['ood']['path'])
    for mode in modes:
        print(system, route, mode, result, flush=True)
        ref, transform = fit_space(train.values, mode)
        scores, control = scores_with_controls(ref, y, transform(multi.values), groups,
                                               transform(test.values), truth)
        boundary = frozen_samples(ref, transform, load, sampling)
        for col in ['sequence_id', 'dataset_role']:
            np.testing.assert_array_equal(boundary[col], old_b[col])
        if mode == 'pca100':
            for name, new, old in [('silhouette', boundary.silhouette, old_b.silhouette),
                                   ('bas', scores, old_c.ba_score)]:
                np.testing.assert_allclose(new, old, rtol=0, atol=1e-12)
                result[name+'_pca_refit_error'] = np.max(np.abs(np.asarray(new)-np.asarray(old)))
            # Keep the exact historic P2/P3 decimals for the before panels.
            boundary['silhouette'] = old_b.silhouette.to_numpy()
            scores = old_c.ba_score.to_numpy()
        bas = pd.DataFrame(dict(sequence_id=multi.ids, class_label=groups, ba_score=scores, invalid_reason=''))
        for kind, frame in [('boundary', boundary), ('multilabel', bas)]:
            out = dest / kind / system / 'routes' / route / mode
            out.mkdir(parents=True, exist_ok=False)
            frame.to_csv(out/'samples.csv', index=False)
            if kind == 'multilabel':
                control.to_csv(out/'control.csv', index=False)
    return result
