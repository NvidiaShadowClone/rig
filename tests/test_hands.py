import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"engine"))
import numpy as np
from hands import section_loops
# Two closed square prisms sliced through their middle.
def box(center):
    x,y,z=center
    v=np.array([[a+x,b+y,c+z] for a in (-.1,.1) for b in (-.01,.01) for c in (-.01,.01)])
    t=np.array([[0,1,3],[0,3,2],[4,6,7],[4,7,5],[0,4,5],[0,5,1],[2,3,7],[2,7,6],[0,2,6],[0,6,4],[1,5,7],[1,7,3]])
    return v,t
class HandTests(unittest.TestCase):
    def test_separate_contours(self):
        a,t=box((0,-.04,0));b,_=box((0,.04,0))
        v=np.concatenate((a,b));tri=np.concatenate((t,t+8))
        loops=section_loops(v,tri,.001,.001,1.)
        self.assertEqual(len(loops),2)
        self.assertTrue(np.allclose(sorted(c[0] for c,_,_ in loops),[-.04,.04],atol=.002))
    def test_empty_plane(self):
        a,t=box((0,0,0))
        self.assertEqual(section_loops(a,t,.5,.001,1.),[])
if __name__=="__main__":unittest.main()
