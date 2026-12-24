import unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
import numpy as np
import refine

class RefinementTests(unittest.TestCase):
    def test_locality_and_mask(self):
        v=np.zeros((8,3))
        v[:,0]=np.arange(8)
        e=np.array([[0,1],[1,2],[2,3],[3,4],[4,5],[6,7]])
        w=np.eye(6,dtype=np.float32)[[0,1,2,3,4,5,0,1]]
        mask=np.ones_like(w,dtype=bool)
        mask[0,1:]=False
        strain=refine.strain_map(len(w),e,np.array([1.,1.,2.,1.,1.,1.]))
        out=refine.proposal(v,e,w,mask,strain)
        np.testing.assert_array_equal(out[[0,6,7]],w[[0,6,7]])
        np.testing.assert_allclose(out.sum(1),1,atol=1e-6)
        self.assertTrue(np.all((out>0).sum(1)<=4))
        self.assertTrue(np.all(out>=0))
        self.assertFalse(np.array_equal(w,out))
        np.testing.assert_array_equal(refine.proposal(v,e,w,mask,strain*0),w)

    def test_fade(self):
        e=np.column_stack((np.arange(24),np.arange(1,25)))
        peak=np.ones(24)
        peak[0]=4.
        w=np.tile([1.,0.],(25,1))
        out=refine.protect(w,1-w,e,peak,3.)
        np.testing.assert_array_equal(out[:6],w[:6])
        self.assertTrue(np.all(np.diff(out[:,1])>=0))
        self.assertEqual(out[-1,1],1.)

if __name__=="__main__":unittest.main()
