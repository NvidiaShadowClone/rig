import unittest
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"engine"))
import numpy as np
from weights import normalize,sanitize,verify
class WeightsTests(unittest.TestCase):
    def test_normalization(self):
        a=np.array([[1.,2,3,4,5,6],[0.,1,0,0,0,0],[1.,1,1,1,1,1]])
        w=normalize(a,4)
        self.assertTrue(np.allclose(w.sum(1),1))
        self.assertTrue(np.all((w>0).sum(1)<=4))
    def test_fallback(self):
        f=np.array([[1.,0,0],[0,1.,0]])
        raw=np.array([[0.,1,0],[0,0,np.nan]])
        mask=f>0
        w=sanitize(raw,f,mask)
        self.assertTrue(np.allclose(w,f))
        q=verify(w,mask)
        self.assertEqual(q["unweighted"],0)
        self.assertEqual(q["outside_local_mask"],0)
    def test_invalid(self):
        q=verify(np.array([[0.,0],[.5,.6]]),np.ones((2,2),bool))
        self.assertEqual(q["unweighted"],1)
        self.assertEqual(q["bad_sums"],2)
if __name__=="__main__":unittest.main()
