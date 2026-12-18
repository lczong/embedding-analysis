"""Package only validated T018 panels, tables, controls and provenance."""
import argparse
import datetime as dt
from importlib.metadata import version
import json
from pathlib import Path
import platform
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from zipfile import ZipFile, ZIP_DEFLATED

from PIL import Image
from pypdf import PdfReader
from matplotlib import font_manager

from unit_l2_tables import (AUDIT, OUT, ROOT, ROUTES, SOURCE, SYSTEMS, WIN, file_digest,
                            read, write_json)
from unit_l2_render import REVIEW, CONFIG, panels


def digest_map(paths, root=None):
    return {str(p.relative_to(root) if root else p): file_digest(p) for p in sorted(set(paths))}


def paper_check():
    results = {}
    for number, letter, spec, style, config in panels():
        directory = OUT/'paper_panels'/f'figure{number}'
        manifest = json.loads((directory/f'{letter}.manifest.json').read_text())
        if manifest['figure_config_sha256'] != file_digest(config) or manifest['spec'] != spec:
            raise ValueError('Figure configuration changed')
        record = manifest['source']
        if record['sha256'] != file_digest(OUT/record['checkpoint']):
            raise ValueError('Panel input changed')
        if record['version_style_sha256'] != file_digest(CONFIG):
            raise ValueError('Style changed')
        for path, digest in manifest['code_sha256'].items():
            if file_digest(ROOT/path) != digest:
                raise ValueError(f'Renderer changed: {path}')
        for stem in (letter, letter+'_legend'):
            for fmt in ('png', 'pdf', 'svg'):
                p = directory/f'{stem}.{fmt}'
                if file_digest(p) != manifest['files_sha256'][p.name]:
                    raise ValueError(f'Digest mismatch: {p}')
            with Image.open(directory/f'{stem}.png') as im:
                if abs(im.info['dpi'][0] - style['dpi']) > .1:
                    raise ValueError('Incorrect PNG resolution')
                im.verify()
            pdf = PdfReader(directory/f'{stem}.pdf')
            svg = ET.parse(directory/f'{stem}.svg')
            if len(pdf.pages) != 1 or not svg.findall('.//{*}path') or svg.findall('.//{*}image'):
                raise ValueError('Expected a single-page PDF and vector SVG')
        with Image.open(REVIEW/f'old_vs_new_{number}_{letter}.png') as pair:
            pair.verify()
        results[number+letter] = record['layout']
    if set(results) != {'2f', '3h', '3i', '4e', '4k', '4l', '5e', '5k'}:
        raise ValueError('Unexpected panel coverage')
    return results


def sources():
    inputs = {}
    runs = {}
    paper_tables = {}
    probes = {}
    audit = AUDIT/'manifest.json'
    expected = json.loads(audit.read_text())['runs']
    for system in SYSTEMS:
        for job in ('performance', *ROUTES):
            run = json.loads((OUT/'runs'/f'{system}_{job}.json').read_text())
            if run['audit_sha256'] != file_digest(audit):
                raise ValueError('Audit changed during production')
            verified = run.pop('inputs')
            inputs.update(verified)
            if job == 'performance':
                old = SOURCE/f'data/{system}/performance/reports/{system}_no_head.md'
                verified[str(old)] = dict(resolved=str(old.resolve()), sha256=file_digest(old))
                inputs[str(old)] = verified[str(old)]
                audit_job = 'part_a_1nn/'+system
            else:
                audit_job = f'scores/{system}/{job}'
                p2 = SOURCE/f'outputs/{system}/_versions/pilot_20261208_p2/artifacts/spaces/{job}'
                meta = json.loads((p2/'manifest.json').read_text())
                for role in ('ood', 'shuffled', 'idr'):
                    entry = meta['inputs'][role]
                    probes[f'{system}/{job}/{role}'] = dict(path=entry['path'], count=3145,
                                                          sha256=verified[entry['path']]['sha256'])
                if job != 'esm2':
                    for name in ('silhouette_samples.csv.gz', 'scores.csv'):
                        path, = [s for s in verified if s.endswith('/'+name)]
                        paper_tables[f'{system}/{job}/{name}'] = dict(path=path, sha256=verified[path]['sha256'])
            if {v['resolved']: v['sha256'] for v in verified.values()} != expected[audit_job]['inputs']:
                raise ValueError(f'Incomplete T016 inputs: {audit_job}')
            runs[f'{system}/{job}'] = run
    if len(paper_tables) != 12 or len(probes) != 24:
        raise ValueError('Missing probe hashes')
    extras = [audit, CONFIG, *[ROOT/f'configs/{s}.json' for s in [*SYSTEMS, 'defaults']],
              *[ROOT/f'paper/figures/figure{i}.json' for i in range(2, 6)],
              AUDIT/'part_b_silhouette/boundary_silhouette_comparison.csv',
              AUDIT/'part_c_bas/bas_pca100_vs_native_l2_summary.csv',
              AUDIT/'part_c_bas/bas_single_class_test_control.csv',
              *AUDIT.glob('part_a_1nn/*/raw_vs_l2_1nn_summary.csv'),
              *AUDIT.glob('part_a_1nn/*/raw_vs_l2_1nn_bins.csv'),
              *AUDIT.glob('scores/*/*/boundary.csv.gz'), *AUDIT.glob('scores/*/*/bas.csv.gz')]
    return dict(verified_inputs=inputs, runs=runs, paper_inputs_sha256=paper_tables,
                locked_probes=probes, additional_inputs_sha256=digest_map(extras))


def tests():
    counts = {}
    for suite in ('tests', 'paper'):
        path = OUT/'logs'/f'{suite}_tests.log'
        text = path.read_text()
        if not re.search(r'^OK$', text, re.M) or re.search(r'^(FAIL|ERROR)', text, re.M):
            raise ValueError(f'Test suite not clean: {suite}')
        count, seconds = re.search(r'Ran (\d+) tests in ([\d.]+)s', text).groups()
        counts[suite] = dict(passed=int(count), seconds=float(seconds), sha256=file_digest(path))
    return counts


def protections(since):
    paths = [SOURCE/p for p in ('outputs/cazy', 'outputs/peptidase', 'outputs/paper', 'paper')]
    command = ['find', *map(str, paths), '-newermt', since, '-print']
    hits = subprocess.check_output(command, text=True).splitlines()
    if hits:
        raise ValueError(f'Live paths changed: {hits[:5]}')
    return dict(command=command, changed=hits)


def release(since, target, check_only=False):
    checks = json.loads((OUT/'anchors.json').read_text())
    if len(checks) != 54:
        raise ValueError('Incomplete anchor matrix')
    for name, item in checks.items():
        tolerance = .01 if name.endswith('original_report_pp') else 1e-12
        if not 0 <= item['max_abs'] <= tolerance:
            raise ValueError(name)
    control = read(OUT/'multilabel/bas_single_class_test_control.csv')
    l1 = control[control.main & control.route.eq(ROUTES[2])]
    wins = l1.groupby('system')['unit_l2_'+WIN].mean().to_dict()
    wins['peptidase_C|S'] = l1[l1.group == 'C|S']['unit_l2_'+WIN].item()
    diff = read(REVIEW/'fig2_5_before_after_diff.csv')
    font = Path(font_manager.findfont('Arial', fallback_to_default=False))
    git = lambda *args: subprocess.check_output(['git', '-C', str(ROOT), *args], text=True).strip()
    paths = [p for p in OUT.rglob('*') if p.is_file() and p != OUT/'manifest.json']
    manifest = dict(
        start_utc=since, finished_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
        commit=git('rev-parse', 'HEAD'), branch=git('branch', '--show-current'),
        baseline=git('rev-parse', 'c903b9a'), t016=git('rev-parse', '302f1ce'),
        python=sys.version, platform=platform.platform(), executable=sys.executable,
        packages={name: version(name) for name in (
            'numpy', 'pandas', 'scipy', 'scikit-learn', 'matplotlib', 'faiss-cpu', 'Pillow', 'pypdf')},
        arial_sha256=file_digest(font), tests=tests(), panels=paper_check(), protected=protections(since),
        anchors=checks, tolerance=1e-12, performance_units='Anchors use fractions. original_report_pp uses percentage points.',
        primary_l1_win=wins, comparison_rows=len(diff),
        before='Re-rendered from archived no_head report and verified GPFS P2/P3 PCA100 tables. '
               'Same axis limits on both sides. Original desktop PNGs unavailable.',
        files_sha256=digest_map(paths, OUT), **sources())
    if check_only:
        print('Release checks passed', wins, len(diff))
        return
    if git('status', '--porcelain'):
        raise ValueError('Commit the production code before packaging')
    if target.exists() or Path(str(target)+'.sha256').exists():
        raise FileExistsError(f'Review package already exists: {target}')
    write_json(OUT/'manifest.json', manifest)
    keep = [p for p in paths if p.relative_to(OUT).parts[0] in
            ('paper_panels', 'before_after_review', 'performance', 'multilabel', 'boundary')
            and 'routes' not in p.relative_to(OUT).parts]
    keep += [OUT/'manifest.json']
    with ZipFile(target, 'x', compression=ZIP_DEFLATED, compresslevel=6) as archive:
        archive.write(ROOT/'docs/UNIT_L2_FIG2_5.md', 'README.md')
        for p in sorted(keep):
            archive.write(p, p.relative_to(OUT))
    with ZipFile(target) as archive:
        if archive.testzip() is not None or len(archive.namelist()) != len(keep)+1:
            raise ValueError('ZIP integrity check failed')
    with Path(str(target)+'.sha256').open('x') as f:
        f.write(file_digest(target)+'  '+target.name+'\n')
    print(target, len(keep)+1, target.stat().st_size, file_digest(target))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--since', required=True, help='UTC timestamp from before worktree creation')
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    release(args.since, SOURCE/'outputs/handoff'/f'{OUT.name}_review_20261218.zip', args.check_only)
