"""Orientation and geometric fitting tests. Does not require Blender."""
import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
import numpy as np
import adaptive

class TestAdaptive(unittest.TestCase):
    def test_round(self):
        t=np.linspace(0,2*np.pi,30)
        v=np.array([(np.cos(a)*np.sin(b),np.sin(a)*np.sin(b),np.cos(b)) for a in t for b in t])
        self.assertIsNone(adaptive.measure(v))

    def test_heading(self):
        rng=np.random.default_rng(13)
        for _ in range(100):
            ang=rng.uniform(-np.pi,np.pi)
            x=np.array([np.cos(ang),np.sin(ang),0])
            y=np.array([-np.sin(ang),np.cos(ang),0])
            half=rng.uniform(.05,.1)
            rows=[]
            for sign in [-1,1]:
                for z in [.02,.11,.18,.2]:
                    for dx in np.linspace(-.02,.02,9):
                        for dy in [-.01,.01]:
                            rows.append((sign*half+dx)*x+(dy-(.045 if z<.05 else 0))*y+[0,0,z])
            v=np.vstack((rows,[[0,0,0],[0,0,1]]))
            frames=list(adaptive.frames(v))
            self.assertTrue(any(np.dot(m[0],x)>.998 and np.dot(m[1],y)>.998 for m in frames))
            for m in frames:self.assertAlmostEqual(np.linalg.det(m),1.)
            self.assertEqual(len(list(adaptive.frames(v,False))),1)
if __name__=='__main__':unittest.main()
