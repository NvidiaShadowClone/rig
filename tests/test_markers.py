import sys,tempfile,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"engine"))
import numpy as np
from markers import LANDMARKS,load,save,validate_rotation,FitError
class MarkersTests(unittest.TestCase):
    def test_roundtrip_and_hash(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"model.obj";p.write_text("test model")
            m=Path(d)/"markers.json";points={"pelvis":np.array([0.,0.,.5]),"elbow.L":np.array([.3,0,.75])}
            save(m,p,points,np.eye(3));out,rot=load(m,p)
            self.assertEqual(set(out),set(points));self.assertTrue(np.allclose(rot,np.eye(3)))
            self.assertTrue(np.allclose(out["elbow.L"],points["elbow.L"]))
            p.write_text("different model")
            with self.assertRaises(FitError):load(m,p)
    def test_rotation_rejects_reflections(self):
        with self.assertRaises(FitError):validate_rotation(np.diag([-1.,1.,1.]))
    def test_landmark_count(self):self.assertEqual(len(LANDMARKS),24)
if __name__=="__main__":unittest.main()
