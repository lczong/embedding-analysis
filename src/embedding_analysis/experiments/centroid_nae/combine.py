"""Join centroid, protein-level and existing rejection results; check anchors and the fixed rule."""
from pathlib import Path

import numpy as np
import pandas as pd

from ..held_out.bootstrap import sign_counts
from ..held_out.validation import digest, require, versions, write_json
from .compute import REPOSITORY, git_state

TOLERANCE = 1e-12


def direction_changes(reference, other):
    """Families whose paired difference changes sign, or is a tie under only one metric."""
    require(reference.index.equals(other.index), 'Families differ between metrics')
    a, b = [np.where(v.abs() <= TOLERANCE, 0, np.sign(v)) for v in (reference, other)]
    return dict(opposite=reference.index[a * b < 0].tolist(), tie_in_one=reference.index[(a == 0) != (b == 0)].tolist())


def verdict(effects):
    """Both systems must agree in direction and both paired 95% CIs must exclude zero."""
    if all(e['ci_lo'] > 0 for e in effects):
        return 'supported'
    if all(e['ci_hi'] < 0 for e in effects):
        return 'supported in the opposite direction'
    return 'not supported'


def family_table(config, system):
    """One row per held-out family; values are fractions / NAE, never percentages."""
    settings, size = config['systems'][system], config['primary_size']
    short = {space: config['spaces'][space]['short'] for space in config['held_out_spaces']}
    held = pd.read_csv(Path(settings['output_root']) / 'tables/held_out_centroid_per_family.csv')
    held = held[held.neighborhood_size.eq(size)]
    protein = pd.read_csv(Path(config['protein_nae_root']) / system / 'per_family.csv')
    rejection = pd.read_csv(Path(settings['formal_results']) / 'rejection_per_family.csv')
    rejection['space'] = rejection.model.map({config['spaces'][s]['formal_name']: s for s in short})
    rejection = rejection.rename(columns=dict(cazy_family='family', cazy_class='family_class', n='n_proteins'))
    keys = ['family_class', 'family', 'n_proteins']
    first = held[held.space.eq('esm2')]
    table = first[[*keys, 'class_candidates']].rename(columns=dict(class_candidates='class_family_count'))
    counts = protein[['family', 'class_candidates']].drop_duplicates()
    table = table.merge(counts.rename(columns=dict(class_candidates='class_train_protein_count')),
                        on='family', validate='one_to_one')
    table['class_train_protein_count'] = table.class_train_protein_count.astype(int)
    table.insert(0, 'system', system)
    columns = [(f'centroid_raw_support_size{size}', held, 'raw'), (f'centroid_nae_size{size}', held, 'nae')]
    for k in config['protein_ks']:
        columns.append((f'protein_nae_k{k}', protein[protein.k.eq(k)], 'nae'))
    columns.append(('existing_formal_rejection_r95_k10', rejection, 'rejection'))
    contrast = [short[config['comparison'][key]] for key in ['space', 'baseline']]
    for name, frame, value in columns:
        wide = frame.pivot(index=keys, columns='space', values=value)[list(short)]
        require(len(wide) == len(table) and not wide.isna().any().any(), f'Incomplete {name}')
        wide.columns = [f'{name}__{short[space]}' for space in wide]
        wide[f'{name}__delta_{contrast[0]}_minus_{contrast[1]}'] = \
            wide[f'{name}__{contrast[0]}'] - wide[f'{name}__{contrast[1]}']
        table = table.merge(wide.reset_index(), on=keys, how='left', validate='one_to_one')
    require(not table.isna().any().any(), 'Incomplete combined table')
    return table.sort_values(['family_class', 'family']).reset_index(drop=True)


def published_purity(path, system):
    """Setting E rows of the centroid experiment record, in percent."""
    names = {'ESM2': 'esm2', 'Direct NCA': 'esm2__l2-frozen-nca', 'L1-conditioned NCA': 'esm2__l1-ft-ce__l2-frozen-nca'}
    header, rows = None, []
    for line in Path(path).read_text().splitlines():
        cells = [c.strip() for c in line.strip().strip('|').split('|')]
        if cells[:4] == ['系统', '路线', '设置', 'family 数']:
            header = [int(c) for c in cells[4:]]
        elif header and len(cells) == 4 + len(header) and cells[0] == system and cells[2] == 'E':
            rows += [(names[cells[1]], k, float(v)) for k, v in zip(header, cells[4:])]
    return rows


def anchor_checks(config, system):
    settings = config['systems'][system]
    tables, formal = Path(settings['output_root']) / 'tables', Path(settings['formal_results'])
    rows = []

    def check(anchor, item, expected, obtained, tolerance):
        rows.append(dict(system=system, anchor=anchor, item=item, expected=expected, obtained=obtained,
                         difference=obtained - expected, tolerance=tolerance,
                         passed=bool(abs(obtained - expected) <= tolerance)))

    key = ['space', 'neighborhood_size']
    summary = pd.read_csv(tables / 'train_centroid_summary.csv').query("metric == 'raw'").set_index(key)
    for space, k, value in published_purity(REPOSITORY / config['purity_record'], system):
        if k in config['neighborhood_sizes']:
            check('train purity (setting E, %)', f'{space} k={k}', value, 100 * summary.loc[(space, k), 'mean'], 5.1e-5)

    names = {config['spaces'][s]['formal_name']: s for s in config['held_out_spaces']}
    ours = pd.read_csv(tables / 'held_out_centroid_per_family.csv').set_index(['space', 'neighborhood_size', 'family']).raw
    old = pd.read_csv(formal / 'parent_per_family.csv')
    old = old[old.M.isin(config['neighborhood_sizes'])]
    old = old.assign(space=old.model.map(names)).set_index(['space', 'M', 'cazy_family']).support
    require(len(old) == len(ours), 'Parent-support family rows differ')
    check('parent support per family', f'max abs difference over {len(ours)} rows', 0.,
          float(np.abs(ours.to_numpy() - old.loc[ours.index].to_numpy()).max()), 1e-9)
    summary = pd.read_csv(tables / 'held_out_centroid_summary.csv').query("metric == 'raw'").set_index(key)
    paired = pd.read_csv(tables / 'held_out_centroid_paired_effects.csv').query("metric == 'raw'")
    paired = paired.set_index(['space', 'baseline', 'neighborhood_size'])
    for row in pd.read_csv(formal / 'parent_summary.csv').itertuples():
        if row.M in config['neighborhood_sizes']:
            for field in ['mean', 'ci_lo', 'ci_hi']:
                check('parent support summary', f'{names[row.model]} size={row.M} {field}', getattr(row, field),
                      summary.loc[(names[row.model], row.M), field], 1e-9)
    for row in pd.read_csv(formal / 'parent_paired_effects.csv').itertuples():
        if row.M in config['neighborhood_sizes']:
            new = paired.loc[(names[row.model], names[row.baseline], row.M)]
            for field, column in [('mean', 'mean'), ('ci_lo', 'ci_lo'), ('ci_hi', 'ci_hi'), ('n_improved', 'n_up'),
                                  ('n_worse', 'n_down'), ('n_equal', 'n_tie')]:
                check('parent support paired', f'{names[row.model]} - {names[row.baseline]} size={row.M} {field}',
                      getattr(row, field), new[column], 1e-9)

    protein = Path(config['protein_nae_root']) / system
    summary = pd.read_csv(protein / 'summary.csv').query("metric == 'nae'").set_index(['space', 'k'])
    paired = pd.read_csv(protein / 'paired_effects.csv').query("metric == 'nae'").set_index(['space', 'baseline', 'k'])
    contrast = config['comparison']['space'], config['comparison']['baseline']
    for k, expected in settings['protein_nae_anchors'].items():
        for space, value in zip(config['held_out_spaces'], expected['means']):
            check(f'protein NAE k={k}', space, value, summary.loc[(space, int(k)), 'mean'], 5.1e-5)
        for field, value in zip(['mean', 'ci_lo', 'ci_hi'], expected['delta']):
            check(f'protein NAE k={k}', f'L1c - Direct {field}', value, paired.loc[(*contrast, int(k)), field], 1.01e-4)
    return pd.DataFrame(rows)


def comparisons(config):
    """The three pre-registered claims: NAE effect, raw effect it would replace, and flips."""
    size, k = config['primary_size'], config['primary_protein_k']
    space, baseline = config['comparison']['space'], config['comparison']['baseline']
    claims = {f'centroid NAE, train->train, k={size}': ('train', 'raw purity, same neighbors'),
              f'centroid NAE, held-out, neighborhood size {size}': ('held_out', 'raw parent support, same neighbors'),
              f'protein NAE, held-out, k={k}': ('protein', f'raw centroid parent support, neighborhood size {size}')}
    result = []
    for claim, (kind, replaced) in claims.items():
        record = dict(claim=claim, raw_metric=replaced, systems={})
        for system, settings in config['systems'].items():
            tables = Path(settings['output_root']) / 'tables'
            centroid = 'train_centroid' if kind == 'train' else 'held_out_centroid'
            effects = {'raw': (tables / f'{centroid}_paired_effects.csv', 'neighborhood_size', size, 'raw'),
                       'nae': (tables / f'{centroid}_paired_effects.csv', 'neighborhood_size', size, 'nae')}
            family = {'raw': tables / f'{centroid}_per_family.csv', 'nae': tables / f'{centroid}_per_family.csv'}
            if kind == 'protein':
                root = Path(config['protein_nae_root']) / system
                effects['nae'], family['nae'] = (root / 'paired_effects.csv', 'k', k, 'nae'), root / 'per_family.csv'
            entry, deltas = {}, {}
            for metric, (path, column, value, name) in effects.items():
                row = pd.read_csv(path)
                row = row[row[column].eq(value) & row.metric.eq(name) & row.space.eq(space) & row.baseline.eq(baseline)]
                require(len(row) == 1, f'Expected one paired effect: {path}')
                entry[metric] = {c: row.iloc[0][c].item() for c in ['mean', 'ci_lo', 'ci_hi', 'n_up', 'n_down', 'n_tie']}
                values = pd.read_csv(family[metric])
                values = values[values[column].eq(value)].pivot(index='family', columns='space', values=metric)
                deltas[metric] = (values[space] - values[baseline]).sort_index()
                counts = sign_counts(deltas[metric])
                require([counts[c] for c in ['n_improved', 'n_worse', 'n_equal']]
                        == [entry[metric][c] for c in ['n_up', 'n_down', 'n_tie']], 'Sign counts disagree')
            entry['direction_changes'] = direction_changes(deltas['raw'], deltas['nae'])
            record['systems'][system] = entry
        for metric in ['raw', 'nae']:
            record[f'verdict_{metric}'] = verdict([s[metric] for s in record['systems'].values()])
        result.append(record)
    return result


def run(config):
    tables = [family_table(config, system) for system in config['systems']]
    checks = pd.concat([anchor_checks(config, system) for system in config['systems']], ignore_index=True)
    claims = comparisons(config)
    roots = {system: Path(s['output_root']) for system, s in config['systems'].items()}
    for (system, root), table in zip(roots.items(), tables):
        table.to_csv(root / 'tables/held_out_family_combined.csv', index=False)
        checks[checks.system.eq(system)].to_csv(root / 'tables/anchor_checks.csv', index=False)
        write_json(root / 'tables/verdicts.json', claims)
        sources = [Path(config['protein_nae_root']) / system / f'{n}.csv' for n in ['per_family', 'summary', 'paired_effects']]
        sources += [Path(config['systems'][system]['formal_results']) / f'{n}.csv'
                    for n in ['rejection_per_family', 'parent_per_family', 'parent_summary', 'parent_paired_effects']]
        write_json(root / 'combine_manifest.json', dict(
            git=git_state(), versions=versions(), rows=dict(held_out_family_combined=len(table)),
            inputs=[dict(path=str(p), bytes=p.stat().st_size, mtime_ns=p.stat().st_mtime_ns, sha256=digest(p)) for p in sources]))
    combined = pd.concat(tables, ignore_index=True)
    combined.to_csv(roots['cazy'] / 'tables/held_out_family_combined_all_systems.csv', index=False)
    print(checks.groupby(['system', 'anchor']).passed.agg(['sum', 'size']).to_string())
    print(checks[~checks.passed].to_string())
    return combined, checks, claims
