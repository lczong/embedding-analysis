"""System-scoped, paired-model workflow with staged publication and reusable caches."""
import argparse
from contextlib import redirect_stderr, redirect_stdout
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import sys
import traceback

from ...config import load_config, local_path
from ...output import indexes, system_root
from ...runtime import Tee
from .config import load_style, repository_analysis
from .results import Results, STAGES
from .validation import digest, require, write_json

STEPS = ['metrics', 'metric-plots', 'local', 'local-plots', 'gallery', 'all']


def product_path(root, relative):
    path = (root / relative).resolve()
    require(path.is_relative_to(root.resolve()), f'Product path leaves workflow: {relative}')
    require(not path.is_relative_to(root / 'artifacts/cache')
            and not path.is_relative_to(root / 'artifacts/.work'), 'Invalid published product path')
    return path


def publish(output, work, step, files, config):
    """Replace only this step's products; roll back if a publication fails."""
    manifest = f'artifacts/workflow/{step}.json'
    record = output / manifest
    old = json.loads(record.read_text())['files'] if record.exists() else {}
    checksums = {name: digest(work / name) for name in sorted(set(files))}
    write_json(work / manifest, dict(step=step, config=config, files=checksums))
    backup = work / '.previous'
    installed, saved = [], []
    try:
        for relative in sorted(set(old) | set(checksums) | {manifest}):
            target = product_path(output, relative)
            if target.exists():
                previous = backup / relative
                previous.parent.mkdir(parents=True, exist_ok=True)
                os.replace(target, previous)
                saved.append(relative)
        for relative in [*checksums, manifest]:
            target = product_path(output, relative)
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(work / relative, target)
            installed.append(relative)
    except BaseException:
        for relative in installed:
            (output / relative).unlink(missing_ok=True)
        for relative in saved:
            os.replace(backup / relative, output / relative)
        raise


def seed_work(output, work, step):
    """Reuse verified per-file caches without mixing stage-owned result manifests."""
    if step not in ['metrics', 'local']:
        return
    cache = output / 'artifacts/cache'
    cache.mkdir(parents=True, exist_ok=True)
    (work / 'artifacts').mkdir(parents=True, exist_ok=True)
    link = work / 'artifacts/cache'
    if not link.exists():
        link.symlink_to(cache, target_is_directory=True)
    require(link.is_symlink() and link.resolve() == cache.resolve(), 'Unexpected staged cache path')
    paths = ['artifacts/scores'] if step == 'metrics' else [
        'artifacts/local/tsne', 'artifacts/local/mds']
    for relative in paths:
        source = output / relative
        if source.exists():
            for path in source.rglob('*'):
                if not path.is_file():
                    continue
                target = work / relative / path.relative_to(source)
                if not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(path, target)


def stage_files(work, step):
    if step in ['metrics', 'local']:
        stage = 'statistics' if step == 'metrics' else 'local'
        results = Results(work, stage)
        # Verify all registered outputs before publishing any of them.
        for relative in results.hashes:
            results.path(relative)
        files = set(results.hashes)
        files.update('artifacts/audit/' + name for name in STAGES[stage])
        if step == 'metrics':
            files.add('artifacts/audit/validation.json')
        else:
            for relative in list(files):
                if relative.startswith('artifacts/local/'):
                    stamp = relative + '.json'
                    require((work / stamp).is_file(), f'Missing local cache stamp: {stamp}')
                    files.add(stamp)
        return files
    return {p.relative_to(work).as_posix() for p in work.rglob('*') if p.is_file()}


def refresh_indexes(output, root):
    from .gallery import build_gallery
    build_gallery(output)
    indexes(root)


def execute(step, cfg, output, analysis, style):
    if step == 'gallery':
        refresh_indexes(output, output.parent)
        return
    work = output / 'artifacts/.work' / step
    if work.exists() and step not in ['metrics', 'local']:
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)
    seed_work(output, work, step)
    log_relative = f'artifacts/logs/{step}.log'
    log = work / log_relative
    log.parent.mkdir(parents=True, exist_ok=True)
    succeeded = False
    try:
        with log.open('w', buffering=1) as stream:
            stream.write(f'Step: {step}\nConfig: {cfg["_config_path"]}\n')
            with redirect_stdout(Tee(sys.stdout, stream)), redirect_stderr(Tee(sys.stderr, stream)):
                if step == 'metrics':
                    from .pipeline import analyze
                    analyze(analysis, cfg['_root'], work)
                elif step == 'local':
                    from .local import analyze_local
                    analyze_local(analysis, cfg['_root'], work)
                else:
                    import matplotlib as mpl
                    # Isolate rcParams so separate steps match an original complete run.
                    with mpl.rc_context():
                        mpl.rcdefaults()
                        if step == 'metric-plots':
                            from .plotting import plot_all
                            from .absolute_plot import plot_absolute
                            from .arrow_plot import plot_arrows
                            plot_all(output, style, destination=work)
                            plot_absolute(output, style, destination=work)
                            plot_arrows(output, style, destination=work)
                        else:
                            from .local_plot import plot_local
                            mpl.rcParams.update({'font.size': 10, 'axes.linewidth': .8,
                                                 'figure.facecolor': 'white', 'axes.facecolor': 'white'})
                            plot_local(output, style, destination=work)
        files = stage_files(work, step) | {log_relative}
        publish(output, work, step, files, analysis if step in ['metrics', 'local'] else style)
        succeeded = True
    except BaseException:
        failed = output / f'artifacts/logs/{step}.failed.log'
        failed.parent.mkdir(parents=True, exist_ok=True)
        if log.exists():
            shutil.copyfile(log, failed)
        with failed.open('a') as stream:
            stream.write(traceback.format_exc())
        raise
    finally:
        if succeeded:
            shutil.rmtree(work)
    refresh_indexes(output, output.parent)
    print(f'Completed {step}: {output}')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=STEPS)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--version', help='Named output version within this system')
    args = parser.parse_args(argv)
    if args.version and not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', args.version):
        parser.error('Invalid version name')
    try:
        cfg = load_config(args.config)
        analysis = repository_analysis(cfg)
        style = load_style(cfg.get('plot', {}).get('held_out', {}))
        require(set(analysis['models']) <= set(style['models']), 'Missing held-out model styles')
        root = system_root(cfg, args.version)
        output = local_path(cfg, str(root / 'held-out'))
        cache = output / 'artifacts/cache'
        cache.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault('MPLCONFIGDIR', str(cache / 'matplotlib'))
        os.environ.setdefault('XDG_CACHE_HOME', str(cache))
        with (output / 'artifacts/.workflow.lock').open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                parser.error('A held-out step is already running in this output version')
            steps = STEPS[:4] if args.step == 'all' else [args.step]
            for step in steps:
                execute(step, cfg, output, analysis, style)
        print(f'Gallery: {(output / "index.html").as_uri()}')
        return output
    except (KeyError, ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
