"""Repository integration: paired inputs, independent stages, publication and versions."""
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from embedding_analysis.config import load_config
from embedding_analysis.experiments.held_out.config import default_config, repository_analysis
from embedding_analysis.experiments.held_out.validation import digest, write_json
from embedding_analysis.experiments.held_out.workflow import main, publish
from test_held_out_pipeline import raw_fixture


def repository_fixture(root):
    native = raw_fixture(root)
    aliases = dict(esm2='esm2', direct_nca='esm2__l2-frozen-nca',
                   l1_conditioned_nca='esm2__l1-ft-ce__l2-frozen-nca')
    roles = dict(train='train', test='test', held_out='unseen')
    settings = {k: v for k, v in native.items() if k not in ['seed', 'metadata', 'models']}
    settings['models'] = {name: dict(route=aliases[name], rejection=spec['rejection'])
                          for name, spec in native['models'].items()}
    style = json.loads(default_config('plotting.json').read_text())
    style['dpi'] = 35
    cfg = dict(system='cazy', seed=42, output_root='outputs',
               preprocessing=dict(normalize='l2', fit_on='train', n_components=2),
               metadata=dict(id_column='sequence_id', class_column='cazy_class', family_column='cazy_family',
                             files={roles[role]: value for role, value in native['metadata'].items()}),
               routes={aliases[name]: dict(dimensions=spec['dimension'], datasets={
                   roles[role]: dict(format='csv', path=relative) for role, relative in spec['embeddings'].items()})
                   for name, spec in native['models'].items()},
               experiments=dict(held_out=settings), plot=dict(held_out=style))
    path = root / 'configs/cazy_held_out.json'
    write_json(path, cfg)
    return path, cfg


class WorkflowTests(unittest.TestCase):
    def test_complete_repository_run_cache_reuse_plot_only_and_versions(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory).resolve()
            config, cfg = repository_fixture(root)
            output = main(['all', '--config', str(config)])
            self.assertEqual(output, root / 'outputs/cazy/held-out')
            self.assertEqual(len(list((output / 'figures').rglob('*.png'))), 25)
            self.assertEqual(len(list(output.glob('index*.html'))), 3)
            self.assertFalse((output / 'figures/index.html').exists())
            self.assertIn('held-out/index.html', (output.parent / 'RESULTS.md').read_text())
            for folder in ['scores', 'audit', 'cache', 'local']:
                self.assertFalse((output / folder).exists())
                self.assertTrue((output / 'artifacts' / folder).is_dir())
            coordinates = {p: digest(p) for p in (output / 'artifacts/local').glob('*/*.coordinates.csv')}
            scores = output / 'artifacts/scores/direct_nca/knn_held_out.csv.gz'
            score_hash = digest(scores)
            cfg['experiments']['held_out']['rejection_k'] = 3
            write_json(config, cfg)
            with patch('embedding_analysis.experiments.held_out.pipeline.protein_neighbors',
                       side_effect=AssertionError('Unexpected kNN recomputation')):
                main(['metrics', '--config', str(config)])
            self.assertEqual(digest(scores), score_hash)
            with patch('embedding_analysis.experiments.held_out.local.fit_mds',
                       side_effect=AssertionError('Unexpected MDS recomputation')), \
                 patch('embedding_analysis.experiments.held_out.local.TSNE.fit_transform',
                       side_effect=AssertionError('Unexpected t-SNE recomputation')):
                main(['local', '--config', str(config)])
            self.assertEqual(coordinates, {p: digest(p) for p in coordinates})
            # A failed new analysis must leave the complete published result intact.
            before = digest(output / 'tables/rejection_operating_points.csv')
            def fail_analysis(config, data_root, destination):
                write_json(destination / 'artifacts/audit/status.json', dict(status='running'))
                raise ValueError('deliberate failure')
            with patch('embedding_analysis.experiments.held_out.pipeline.analyze', side_effect=fail_analysis):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    main(['metrics', '--config', str(config)])
            self.assertEqual(digest(output / 'tables/rejection_operating_points.csv'), before)
            self.assertEqual(json.loads((output / 'artifacts/audit/status.json').read_text())['status'], 'complete')
            # All raw inputs can be offline while figures are regenerated from persisted results.
            analysis = repository_analysis(load_config(config))
            inputs = set(analysis['metadata'].values())
            inputs.update(p for spec in analysis['models'].values() for p in spec['embeddings'].values())
            for relative in inputs:
                (root / relative).unlink()
            main(['metric-plots', '--config', str(config)])
            main(['local-plots', '--config', str(config)])
            self.assertEqual(coordinates, {p: digest(p) for p in coordinates})
            # A new version never borrows statistics from the default version.
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(['metric-plots', '--config', str(config), '--version', 'empty'])
            self.assertFalse((root / 'outputs/cazy/_versions/empty/held-out/figures').exists())

    def test_config_validates_pair_mapping_and_input_requirements(self):
        with tempfile.TemporaryDirectory() as directory:
            path, cfg = repository_fixture(Path(directory))
            loaded = load_config(path)
            translated = repository_analysis(loaded)
            self.assertEqual(translated['models']['direct_nca']['dimension'], 8)
            self.assertNotIn('test', translated['models']['esm2']['embeddings'])
            del loaded['routes']['esm2__l2-frozen-nca']['datasets']['test']
            with self.assertRaisesRegex(ValueError, 'requires test'):
                repository_analysis(loaded)
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(['gallery', '--config', str(path), '--version', '../escape'])

    def test_failed_statistics_resume_verified_distance_cache(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            path, _ = repository_fixture(Path(directory).resolve())
            output = path.parent.parent / 'outputs/cazy/held-out'
            with patch('embedding_analysis.experiments.held_out.rejection.calculate',
                       side_effect=ValueError('interrupted after distances')):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    main(['metrics', '--config', str(path)])
            self.assertFalse((output / 'tables').exists())
            self.assertTrue((output / 'artifacts/.work/metrics/artifacts/scores').is_dir())
            with patch('embedding_analysis.experiments.held_out.pipeline.protein_neighbors',
                       side_effect=AssertionError('Verified partial distances must be reused')):
                main(['metrics', '--config', str(path)])
            self.assertTrue((output / 'tables/rejection_operating_points.csv').exists())
            self.assertFalse((output / 'artifacts/.work/metrics').exists())

    def test_publication_rolls_back_and_removes_only_owned_files(self):
        with tempfile.TemporaryDirectory() as directory:
            output, work = Path(directory)/'output', Path(directory)/'work'
            output.mkdir(); work.mkdir()
            (work/'result.txt').write_text('old')
            (work/'obsolete.txt').write_text('old')
            publish(output, work, 'metrics', ['result.txt', 'obsolete.txt'], {})
            (output/'unrelated.txt').write_text('keep')
            (work/'result.txt').write_text('new')
            original = os.replace
            failed = False
            def once(src, dst):
                nonlocal failed
                if Path(src) == work/'result.txt' and not failed:
                    failed = True
                    raise OSError('publication failure')
                return original(src, dst)
            with patch('embedding_analysis.experiments.held_out.workflow.os.replace', side_effect=once):
                with self.assertRaisesRegex(OSError, 'publication failure'):
                    publish(output, work, 'metrics', ['result.txt'], {})
            self.assertEqual((output/'result.txt').read_text(), 'old')
            self.assertTrue((output/'obsolete.txt').exists())
            publish(output, work, 'metrics', ['result.txt'], {})
            self.assertEqual((output/'result.txt').read_text(), 'new')
            self.assertFalse((output/'obsolete.txt').exists())
            self.assertEqual((output/'unrelated.txt').read_text(), 'keep')
