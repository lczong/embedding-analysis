"""Three-model rejection/local analysis with native peptidase label columns."""
import contextlib
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import pandas as pd

from embedding_analysis.experiments.held_out.workflow import main
from embedding_analysis.experiments.held_out.validation import write_json
from test_held_out_workflow import repository_fixture


class ThreeModelTests(unittest.TestCase):
    def test_peptidase_three_models_complete_run(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory).resolve()
            path, cfg = repository_fixture(root)
            cfg['system'] = 'peptidase'
            cfg['metadata'].update(class_column='peptidase_class', family_column='peptidase_family')
            for relative in cfg['metadata']['files'].values():
                frame = pd.read_csv(root/relative, sep='\t').rename(columns={
                    'cazy_class': 'peptidase_class', 'cazy_family': 'peptidase_family'})
                frame.peptidase_class = frame.peptidase_class.replace({'GH': 'S', 'GT': 'M'})
                frame.peptidase_family = frame.peptidase_family.str.replace('GH', 'S').str.replace('GT', 'M')
                frame.to_csv(root/relative, sep='\t', index=False)
            test_path = 'raw_test.csv'
            shutil.copyfile(root/cfg['routes']['esm2__l2-frozen-nca']['datasets']['test']['path'], root/test_path)
            cfg['routes']['esm2']['datasets']['test'] = dict(format='csv', path=test_path)
            cfg['experiments']['held_out']['models']['esm2']['rejection'] = True
            style = cfg['plot']['held_out']
            style.update(class_order=['S','M'], class_colors={'S':'#f58231','M':'#4363d8'},
                         class_label_colors={'S':'#A64B00','M':'#30479C'})
            style['rejection95']['size_inches'] = [3.4,6.1]
            write_json(path,cfg)
            output = main(['all','--config',str(path)])
            expected = {'esm2','direct_nca','l1_conditioned_nca'}
            points = pd.read_csv(output/'tables/rejection_operating_points.csv')
            self.assertEqual(set(points.model),expected)
            local = pd.read_csv(output/'artifacts/local/heldout_plot_decisions.csv')
            self.assertEqual(set(local.model),expected)
            self.assertEqual(set(local.cazy_class),{'S','M'})
            paired = pd.read_csv(output/'tables/rejection_paired_effects.csv')
            self.assertEqual(paired.baseline.tolist(),['direct_nca'])
            self.assertEqual(paired.model.tolist(),['l1_conditioned_nca'])
            audit = json.loads((output/'artifacts/audit/analysis_config.json').read_text())
            self.assertEqual(audit['metadata_columns'][1],'peptidase_class')
