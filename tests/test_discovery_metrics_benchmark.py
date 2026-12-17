"""Small exact checks independent of the GPFS fixtures."""
import unittest
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from embedding_analysis.experiments.discovery_benchmark.graph import others
from embedding_analysis.experiments.discovery_benchmark.metrics import (
    METRICS, Scorer, evaluate, pair_summary, rank_scores, silhouette)
from embedding_analysis.experiments.discovery_benchmark.mixed import (
    OLD, NEW, NT, gcd, majority, states, truth_table)
from embedding_analysis.experiments.discovery_benchmark.prepare import cross_family, nearest_mean


class Benchmark(unittest.TestCase):
    def test_duplicates(self):
        x = np.zeros((20, 3), np.float32)
        d,i = others(x,10)
        self.assertFalse((i==np.arange(len(x))[:,None]).any())
        self.assertEqual(d.max(),0)

    def test_ordered_pairs(self):
        for n in [2,6,258]:
            x = np.random.default_rng(42).normal(size=(n,3))
            a,diam,q = pair_summary(x,block=31)
            ref = cdist(x,x)
            np.testing.assert_allclose(a,ref.sum(1)/(n-1))
            self.assertAlmostEqual(q,np.quantile(ref[~np.eye(n,dtype=bool)],.95))
            self.assertAlmostEqual(diam,ref.max())

    def test_leave_family_out(self):
        x = np.arange(30,dtype=np.float32)[:,None]
        y = np.repeat(["a","b"],15)
        d = cdist(x,x)
        d[y[:,None]==y] = np.inf
        expected = np.sort(d,axis=1)[:,:10].mean(1)
        np.testing.assert_allclose(cross_family(x,y),expected)

    def test_full_silhouette_reference(self):
        ref = np.array([[0],[5],[6],[7]],np.float32)
        names = np.array(["a","a","b","b"])
        self.assertEqual(nearest_mean(ref,ref[:1],names)[0],2.5)
        self.assertEqual(nearest_mean(ref,ref[:1],names,names[:1])[0],6.5)
        np.testing.assert_allclose(silhouette(np.array([1.,2.]),np.array([2.,1.])),[.5,-.5])

    def test_score_definitions(self):
        s = Scorer.__new__(Scorer)
        s.q = np.array([[0],[2]],np.float32)
        s.ext, s.b, s.u = np.array([2.,6.]), np.array([5.,5.]),np.array([.3,.9])
        s.tau, s.scale = 2., 4.
        s.centers = np.array([[3.],[6.]])
        s.spreads = np.array([1.,1.])
        f = s.score(np.arange(2))
        self.assertAlmostEqual(f["C1"],.5)
        self.assertAlmostEqual(f["C2"],1/3)
        self.assertAlmostEqual(f["C3"],.6)
        self.assertEqual(f["C4"],-1)
        self.assertEqual(f["C5_strict"],1)
        self.assertAlmostEqual(f["C5_robust"],1.1)
        self.assertEqual(f["I_relative"],-.5)
        self.assertEqual(f["R95_frac"],.5)

    def test_gate_strict_and_rank(self):
        frame = pd.DataFrame(dict(E_ext=[1.,2.,3.,.8],I_knn=[0.,-1.,-2.,-3.],I_pair=[-1.,-2.,-1.,0.]))
        f = rank_scores(frame)
        self.assertEqual(f.S1_gated.idxmax(),1)
        self.assertEqual(f.S2_gated.idxmax(),2)
        self.assertEqual(f.S1_rank[1],f.S1_rank[2])
        self.assertEqual(f.S1_rank[0],1.)
        self.assertEqual(f.S1_rank[3],.8)

    def test_no_positives(self):
        f = pd.DataFrame({m:[1,2] for m in METRICS}).assign(positive=False,truth="")
        self.assertTrue(evaluate(f,2).auprc.isna().all())

    def test_fpr(self):
        f = pd.DataFrame({m:np.arange(11) for m in METRICS})
        f = f.assign(positive=f.C1<10,truth=f.C1,kind="core")
        row = evaluate(f,10,True).iloc[0]
        self.assertEqual(row.tpr,.9)
        self.assertEqual(row.fpr_core,1.)
        self.assertEqual(row.top_hits,9)

    def test_parent_tie(self):
        self.assertEqual(majority(np.ones((2,1)),np.array([[0.],[4.]]),np.array(["B","A"])),"B")

    def test_global_assignment_and_prefilter_denominator(self):
        f = pd.DataFrame(dict(role=[OLD,OLD,NEW,NEW,NEW,NT],family=["a","a","b","b","b",""],
                              cluster=[0,0,1,-1,-1,0],rejected=[False,False,True,False,False,True]))
        stats = gcd(f)
        self.assertAlmostEqual(stats["acc_all"],.6)
        self.assertAlmostEqual(stats["acc_new"],1/3)
        info,jac = truth_table(f)
        self.assertFalse(info.positive.any())
        self.assertAlmostEqual(jac.jaccard.iloc[0],1/3)

    def test_full_rejection_overrides_parent(self):
        f = pd.DataFrame(dict(role=[OLD,NEW,NT],family=["a","b",""],nn=["a","a","a"],
                              vote=["A","B","B"],parent=["A","B",""],rejected=[False,True,True],
                              cohesive=[False,False,False]))
        r = states(f)
        self.assertEqual(r["partial"],0)
        self.assertEqual(r["partial_gate_vote"],1)
        self.assertAlmostEqual(r["acc"],2/3)
