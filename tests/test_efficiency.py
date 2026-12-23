"""Small regression cases for resource sizing, geometry and shared relaxation."""
from pathlib import Path
import sys,unittest
from unittest.mock import patch
import numpy as np
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'engine'),str(Path(__file__).resolve().parents[1])]
import resources
from surface import measures
from weights import smooth_series,normalize,sanitize

class Efficiency(unittest.TestCase):
    def test_budget(self):
        with patch('resources.free_ram',return_value=512*1024**2):
            self.assertEqual(resources.worker_count(),1)
        self.assertLessEqual(resources.worker_count(1),1)
        self.assertEqual(resources.worker_env()['OPENBLAS_NUM_THREADS'],'1')

    def test_geometry(self):
        rng=np.random.default_rng(451)
        v=rng.normal(size=(19000,3))
        t=rng.integers(len(v),size=(33001,3))
        xyz=v[t]
        a,b=xyz[:,1]-xyz[:,0],xyz[:,2]-xyz[:,0]
        np.testing.assert_allclose(measures(v,t),np.linalg.norm(np.cross(a,b),axis=1),atol=1e-12)
        np.testing.assert_allclose(measures(v,t[:,:2]),np.linalg.norm(a,axis=1),atol=1e-12)

    def test_shared_passes(self):
        rng=np.random.default_rng(79)
        e=rng.integers(94,size=(183,2))
        for dtype in (np.float64,np.float32):
            seed=normalize(rng.random((100,21)).astype(dtype),4)
            mask=rng.random(seed.shape)>.12
            results=dict(smooth_series(seed,e,mask,seed))
            a,b=e.T
            src,dst=np.r_[a,b],np.r_[b,a]
            degree=np.bincount(src,minlength=len(seed))[:,None].astype(np.float32)
            q=seed.copy()
            for step in range(1,19):
                acc=np.zeros_like(seed)
                np.add.at(acc,src,q[dst])
                q=normalize(np.where(degree>0,.55*q+.45*acc/np.maximum(degree,1),q)*mask,q.shape[1])
                if step in (6,18):
                    np.testing.assert_allclose(results[step],sanitize(q,seed,mask),atol=2e-5)
if __name__=='__main__':unittest.main()
