import tempfile
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
from embedding_analysis.experiments.held_out.centroid_nae import calculate_model
from embedding_analysis.experiments.held_out.local import representatives, select_families
from embedding_analysis.experiments.held_out.sensitivity import calculate


class ExtensionTests(unittest.TestCase):
    def test_large_m_reaches_full_nae_while_support_stays_capped(self):
        train=pd.DataFrame(dict(sequence_id=['a','b','c','d'],cazy_family=['AA1','GH1','GH2','GH3'],cazy_class=['AA','GH','GH','GH']))
        held=pd.DataFrame(dict(sequence_id=['q'],cazy_family=['AA9'],cazy_class=['AA']))
        reference=np.array([[1.,0.],[0.,1.],[-1.,0.],[0.,-1.]],dtype=np.float32)
        with tempfile.TemporaryDirectory() as d:
            result=calculate_model('m',train,held,reference,reference[:1],[1,3],Path(d))
        row=result[result.M.eq(3)].iloc[0]
        self.assertEqual((row.nae,row.N_c,row.n_candidates),(1.,1,4))
        self.assertAlmostEqual(row.support,1/3)
        self.assertAlmostEqual(row.maximum_possible_support,1/3)

    def test_local_selection_uses_whole_query_cohort(self):
        reps=np.array([[1.,0.],[0.,1.],[-1.,0.]],dtype=np.float32)
        info=pd.DataFrame(dict(cazy_family=['GH1','GH2','GH3']))
        selected=select_families(np.array([[1.,0.],[0.,1.],[0.,1.]],np.float32),reps,info,2)
        self.assertEqual(selected.cazy_family.tolist(),['GH2','GH1'])

    def test_representative_is_real_member_with_deterministic_tie(self):
        meta=pd.DataFrame(dict(sequence_id=['a','b','c'],cazy_family=['GH1']*3,cazy_class=['GH']*3))
        x=np.array([[1.,0.],[0.,1.],[1.,0.]],np.float32)
        reps,info=representatives(x,meta)
        np.testing.assert_array_equal(reps,x[:1])
        self.assertEqual(info.sequence_id.iloc[0],'a')

    def test_each_k_is_calibrated_separately(self):
        cal=pd.DataFrame(dict(sequence_id=['c1','c2'],cazy_family=['GH1']*2,cazy_class=['GH']*2,
                              score_k1=[1.,2.],score_k3=[4.,8.]))
        held=pd.DataFrame(dict(sequence_id=['h'],cazy_family=['GH9'],cazy_class=['GH'],score_k1=[3.],score_k3=[7.]))
        config=dict(rejection_ks=[1,3],rejection_k=1,calibration_target=.95,quantile_method='higher',parent_M=[1],sensitivity_M=[1])
        with tempfile.TemporaryDirectory() as d:
            out=Path(d);(out/'tables').mkdir()
            calculate({'m':dict(calibration=cal,known_evaluation=cal,held_out=held)},pd.DataFrame(dict(M=[1])),config,out)
            rates=pd.read_csv(out/'tables/k_sensitivity_per_family.csv')
        np.testing.assert_array_equal(rates.threshold,[2.,8.])
        np.testing.assert_array_equal(rates.rejection,[1.,0.])
