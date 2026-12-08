"""Score one system: train->train and held-out->train family-centroid neighborhoods."""
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import pandas as pd

from ..held_out.data import read_metadata
from ..held_out.parent_support import centroids
from ..held_out.validation import digest, require, source_manifest, versions, write_json
from .metrics import (class_breakdown, held_out_per_family, held_out_scores, paired_effects,
                      summarize, train_scores)

REPOSITORY = Path(__file__).resolve().parents[4]


def load_config(path):
    config = json.loads(Path(path).read_text())
    sizes = config['neighborhood_sizes']
    require(sizes == sorted(set(sizes)) and config['primary_size'] in sizes, 'Invalid neighborhood sizes')
    require(set(config['comparison'].values()) <= set(config['held_out_spaces']) <= set(config['spaces']),
            'Comparison and held-out spaces must be configured')
    return config


def git_state():
    run = lambda *args: subprocess.run(['git', '-C', str(REPOSITORY), *args], check=True,
                                       capture_output=True, text=True).stdout.strip()
    return dict(commit=run('rev-parse', 'HEAD'), branch=run('branch', '--show-current'),
                uncommitted=run('status', '--porcelain').splitlines())


def input_record(path, known_hashes, registry_sources):
    """Hash the file; it must match the published input record or be a registered default space."""
    path = Path(path)
    stat, sha = path.stat(), digest(path)
    if str(path) in known_hashes:
        require(known_hashes[str(path)] == sha, f'Input differs from the held-out input record: {path}')
        check = 'sha256 equals held_out_inputs record'
    else:
        require(str(path) in registry_sources, f'Unregistered input: {path}')
        check = 'registry default space, preferred file'
    return dict(path=str(path), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns, sha256=sha, verified=check)


def registry_files(path, system):
    records = json.loads(Path(path).read_text())['representations']
    return {f['resolved_source'] for r in records
            if r['dataset'] == system and r['model'] == 'esm2-650m' and r['default']
            for f in r['files'] if f['preferred_for_slot']}


def labels(path, system):
    """Standard held-out schema: sequence_id, cazy_class, cazy_family, in lexical ID order."""
    return read_metadata(path, ['sequence_id', f'{system}_class', f'{system}_family'])


def load_normalized(path, ids, dimension, chunk_size=2048, tolerance=1e-5):
    """Same float32 row-L2 arithmetic as held_out.data.normalized_embeddings, aligned by ID.

    That loader asserts unit norms to 1e-6 in float32, which rounding alone exceeds in the
    1280d fine-tuned spaces (1.4e-6). Here the deviation is measured in float64 and returned.
    """
    values, expected = np.empty((len(ids), dimension), dtype=np.float32), pd.Index(ids)
    seen, deviation = np.zeros(len(ids), dtype=bool), 0.
    for frame in pd.read_csv(path, header=None, chunksize=chunk_size):
        names = frame.iloc[:, 0].astype(str)
        positions = expected.get_indexer(names)
        require(names.is_unique and (positions >= 0).all() and not seen[positions].any(),
                f'Duplicate or unexpected IDs in {path}')
        x = frame.iloc[:, 1:].to_numpy(dtype=np.float32)
        require(x.shape[1] == dimension and np.isfinite(x).all(), f'Invalid embedding values: {path}')
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        require((norms > 0).all(), f'Zero norm embedding: {path}')
        x /= norms
        deviation = max(deviation, float(np.abs(np.linalg.norm(x.astype(np.float64), axis=1) - 1).max()))
        values[positions], seen[positions] = x, True
    require(seen.all(), f'Embedding file is missing {int((~seen).sum())} IDs: {path}')
    require(deviation < tolerance, f'Normalization failed: {path}')
    return values, deviation


def run(config, system):
    settings = config['systems'][system]
    output = Path(settings['output_root'])
    require(not (output / 'manifest.json').exists(), f'Refusing to overwrite completed output: {output}')
    for name in ['tables', 'artifacts']:
        (output / name).mkdir(parents=True, exist_ok=True)
    started, sizes = time.monotonic(), config['neighborhood_sizes']
    git = git_state()
    hashes = {f['source']: f['sha256'] for f in
              json.loads((REPOSITORY / settings['input_record']).read_text())['files']}
    registered = registry_files(config['registry'], system)
    metadata = {role: REPOSITORY / path for role, path in settings['metadata'].items()}
    train, held = [labels(metadata[role], system) for role in ['train', 'held_out']]
    expected = settings['expected_counts']
    counts = dict(train=len(train), known_families=train.cazy_family.nunique(),
                  held_out=len(held), held_out_families=held.cazy_family.nunique())
    require(counts == expected, f'Unexpected cohort sizes: {counts}')
    queries = held.rename(columns=dict(cazy_class='family_class', cazy_family='family'))
    inputs, train_frames, held_frames, query_frames = [], [], [], []
    for space, source in settings['sources'].items():
        dimension, arrays = config['spaces'][space]['dimension'], {}
        roles = ['train'] + (['held_out'] if space in config['held_out_spaces'] else [])
        for role in roles:
            record = input_record(source[role], hashes, registered)
            ids = (train if role == 'train' else held).sequence_id
            arrays[role], deviation = load_normalized(source[role], ids, dimension)
            inputs.append(dict(space=space, role=role, rows=len(ids), max_unit_norm_deviation=deviation, **record))
        centers, known = centroids(arrays['train'], train)
        known = known.rename(columns=dict(cazy_family='family', cazy_class='family_class', n_reference='n_train'))
        train_frames.append(train_scores(centers, known, sizes).assign(space=space))
        if 'held_out' in arrays:
            scores = held_out_scores(arrays['held_out'], queries, centers, known, sizes)
            query_frames.append(scores.assign(space=space))
            held_frames.append(held_out_per_family(scores).assign(space=space))
        print(f'{system} {space}: done at {time.monotonic() - started:.0f}s', flush=True)
        del arrays
    write_tables(config, output, pd.concat(train_frames, ignore_index=True), pd.concat(held_frames, ignore_index=True))
    pd.concat(query_frames, ignore_index=True).to_csv(output / 'artifacts/held_out_centroid_per_query.csv.gz', index=False)
    class_sizes = known.family_class.value_counts().sort_index()
    write_json(output / 'manifest.json', dict(
        system=system, config=config, git=git, versions=versions(), host=os.uname().nodename,
        code_sha256={p.name: digest(p) for p in sorted(Path(__file__).parent.glob('*.py'))},
        held_out_code_sha256=source_manifest(), elapsed_seconds=time.monotonic() - started,
        metadata={role: dict(path=str(path), sha256=digest(path)) for role, path in metadata.items()},
        inputs=inputs, counts=counts, families_per_class=class_sizes.to_dict(),
        excluded_for_zero_matching_candidates=dict(classes=class_sizes.index[class_sizes.eq(1)].tolist()),
        table_rows={p.name: len(pd.read_csv(p)) for p in sorted((output / 'tables').glob('*.csv'))}))


def write_tables(config, output, train, held):
    tables, space, baseline = output / 'tables', config['comparison']['space'], config['comparison']['baseline']
    options = config['bootstrap_replicates'], config['seed']
    for name, frame, spaces in [('train_centroid', train, list(config['spaces'])),
                                ('held_out_centroid', held, config['held_out_spaces'])]:
        contrasts = [(space, baseline)] + [(s, 'esm2') for s in spaces if s != 'esm2']
        frame.to_csv(tables / f'{name}_per_family.csv', index=False)
        summarize(frame, spaces, *options).to_csv(tables / f'{name}_summary.csv', index=False)
        paired_effects(frame, contrasts, *options).to_csv(tables / f'{name}_paired_effects.csv', index=False)
        class_breakdown(frame, space, baseline).to_csv(tables / f'{name}_by_class.csv', index=False)
    # Expected to have a header only: recorded explicitly rather than assumed.
    train[train.nae_status.ne('ok')].to_csv(tables / 'train_centroid_exclusions.csv', index=False)
    held[held.n_valid_nae.ne(held.n_proteins)].to_csv(tables / 'held_out_centroid_exclusions.csv', index=False)
