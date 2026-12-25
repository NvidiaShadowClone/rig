"""Editing one coordinate of joints.json and running again. No Blender needed."""
import json,sys,tempfile,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from mesh_tools import ROOT,load_glb,lowered_arms
import adaptive,corrections
from fit import FitError,fit,sampled_surface
from hands import extend_hands
from markers import LANDMARKS,construct,from_bones,load,save
from weights import geometry_weights
from mesh_tools import edges_of

TURN=np.array([[0.,0.,1.],[1.,0.,0.],[0.,1.,0.]])   # imported axes to upright axes
ARM=["elbow.L","wrist.L","palm.L"]
inside=lambda v,t,bones,height:{"passed":True,"inside_fraction":1.,"samples_inside_per_bone":{}}
outside=lambda v,t,bones,height:{"passed":False,"inside_fraction":0.,"samples_inside_per_bone":{}}

class Corrections(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.upright,cls.t=load_glb(ROOT/"examples/mannequin_T.glb")
        cls.v=cls.upright@TURN                       # what the importer would deliver
        cls.bones,cls.notes=fit(cls.upright,sampled_surface(cls.upright,cls.t))
        cls.H=cls.notes["height"]
    def setUp(self):
        corrections.latest=None
        self.dir=tempfile.TemporaryDirectory();self.addCleanup(self.dir.cleanup)
        self.source=Path(self.dir.name)/"model.glb";self.source.write_bytes(b"model")
    def written(self,bones=None,**extra):
        corrections.remember(bones or self.bones,TURN,**extra)
        return corrections.write(self.dir.name,self.source)
    def edit(self,path,change):
        doc=json.loads(path.read_text(encoding="utf-8"));change(doc)
        path.write_text(json.dumps(doc),encoding="utf-8");return path
    def rebuild(self,path,v=None,check=inside,hands="body",method="auto"):
        self.report={}
        return corrections.rebuild(corrections.read(path,self.source),self.v if v is None else v,self.t,hands,method,check,self.report)
    def assertPoints(self,got,want,tolerance=1e-9):
        for n in LANDMARKS:self.assertLess(np.abs(got[n]-want[n]).max(),tolerance,n)

    def test_file_is_in_imported_coordinates_and_loads_as_plain_markers(self):
        points,rotation=load(self.written(),self.source)
        self.assertEqual(set(points),set(LANDMARKS));np.testing.assert_allclose(rotation,TURN)
        fitted=from_bones(self.bones)
        for n,q in points.items():
            np.testing.assert_allclose(TURN@q,fitted[n],atol=1e-12)
            self.assertTrue(np.all(q>self.v.min(0)-.03*self.H) and np.all(q<self.v.max(0)+.03*self.H),n)
        self.assertGreater(np.abs(points["head_top"]-fitted["head_top"]).max(),.1)

    def test_nothing_is_written_without_a_skeleton(self):
        self.assertIsNone(corrections.write(self.dir.name,self.source))
        self.assertFalse((Path(self.dir.name)/"joints.json").exists())

    def test_first_failed_fit_is_kept_until_a_better_one(self):
        corrections.remember(self.bones,TURN,tentative=True)
        corrections.remember(self.bones,np.eye(3),tentative=True)
        np.testing.assert_array_equal(corrections.latest["matrix"],TURN)
        corrections.remember(self.bones,np.eye(3))
        np.testing.assert_array_equal(corrections.latest["matrix"],np.eye(3))

    def test_unchanged_file_gives_the_same_skeleton(self):
        r=self.rebuild(self.written())
        np.testing.assert_allclose(r.matrix,TURN);self.assertIsNone(r.style)
        self.assertEqual(sorted((b.name,b.parent,b.region) for b in r.bones),sorted((b.name,b.parent,b.region) for b in self.bones))
        self.assertPoints(from_bones(r.bones),from_bones(self.bones))
        self.assertEqual(self.report["joint_corrections"]["edited"],[])
        self.assertEqual(self.report["joint_corrections"]["carried"],[])
        self.assertEqual(r.notes["front_axis"],self.notes["front_axis"])

    def test_elbow_carries_wrist_and_palm_only(self):
        offset=np.array([.004,-.006,.008])*self.H     # in imported axes
        path=self.edit(self.written(),lambda d:d["landmarks"].update({"elbow.L":(np.array(d["landmarks"]["elbow.L"])+offset).tolist()}))
        want=from_bones(self.bones)
        for n in ARM:want[n]=want[n]+TURN@offset
        self.assertPoints(from_bones(self.rebuild(path).bones),want)
        moved=self.report["joint_corrections"]
        self.assertEqual([x["joint"] for x in moved["edited"]],["elbow.L"])
        self.assertEqual([x["joint"] for x in moved["carried"]],["wrist.L","palm.L"])
        np.testing.assert_allclose(moved["carried"][0]["offset"],offset,atol=1e-9)

    def test_carry_can_be_switched_off(self):
        def change(d):d["landmarks"]["elbow.L"][1]+=.01*self.H;d["carry"]=False
        want=from_bones(self.bones);want["elbow.L"]=want["elbow.L"]+TURN[:,1]*.01*self.H
        self.assertPoints(from_bones(self.rebuild(self.edit(self.written(),change)).bones),want)

    def test_plan_follows_one_limb(self):
        old={n:np.zeros(3) for n in LANDMARKS};step=np.array([1.,0,0])
        def carried(**moves):
            new=dict(old);new.update({k.replace("_L",".L"):v for k,v in moves.items()})
            points,edited,extra=corrections.plan(old,new)
            return points,extra
        self.assertEqual(carried(hip_L=step)[1],["knee.L","ankle.L","ball.L","toe.L"])
        self.assertEqual(carried(chest=step)[1],[])
        points,extra=carried(elbow_L=step,wrist_L=3*step)
        self.assertEqual(extra,["palm.L"]);np.testing.assert_array_equal(points["palm.L"],3*step)
        np.testing.assert_array_equal(points["wrist.L"],3*step)

    def test_a_joint_left_out_counts_as_unedited(self):
        path=self.edit(self.written(),lambda d:d["landmarks"].pop("knee.R"))
        self.assertPoints(from_bones(self.rebuild(path).bones),from_bones(self.bones))

    def test_corrected_file_can_be_corrected_again(self):
        path=self.edit(self.written(),lambda d:d["landmarks"]["elbow.L"].__setitem__(0,d["landmarks"]["elbow.L"][0]+.01*self.H))
        first=from_bones(self.rebuild(path).bones)
        again=corrections.write(self.dir.name,self.source)
        self.assertPoints(from_bones(self.rebuild(again).bones),first)
        self.assertEqual(self.report["joint_corrections"]["edited"],[])

    def test_fingers_are_found_again_from_the_same_start(self):
        v,t=load_glb(ROOT/"examples/mannequin_fingers.glb")
        bones,notes=fit(v,sampled_surface(v,t));start=from_bones(bones)
        bones=extend_hands(v,t,bones,notes,"required");self.assertEqual(len(bones),51)
        path=self.written(bones,start=start);self.t=t
        r=self.rebuild(path,v@TURN,hands="required")
        for a,b in zip(sorted(r.bones,key=lambda b:b.name),sorted(bones,key=lambda b:b.name)):
            self.assertEqual(a.name,b.name)
            np.testing.assert_allclose(np.r_[a.head,a.tail],np.r_[b.head,b.tail],atol=1e-8)
        plain=self.rebuild(path,v@TURN,hands="body")
        self.assertEqual(len(plain.bones),21);self.assertPoints(from_bones(plain.bones),from_bones(bones))

    def test_lowered_arms_keep_their_solution(self):
        v,t=load_glb(ROOT/"examples/mannequin_A.glb")
        bones,_=fit(v,sampled_surface(v,t));w,_,_=geometry_weights(v,bones,edges_of(t))
        v=lowered_arms(v,w,bones);info=adaptive.measure(v)
        self.assertIsNotNone(info);self.t=t
        for mode in ("measured","local"):
            bones,_,unit=adaptive.fit(info,v,mode=="local")
            path=self.written(bones,solution=mode)
            r=self.rebuild(path,v@TURN)
            self.assertEqual(r.style,info[0]);self.assertPoints(from_bones(r.bones),from_bones(bones))
            self.assertPoints(from_bones(r.unit),from_bones(unit));np.testing.assert_allclose(r.chart,info[1],atol=1e-9)
            with self.assertRaisesRegex(FitError,"hands"):self.rebuild(path,v@TURN,hands="required")
            with self.assertRaisesRegex(FitError,"heat"):self.rebuild(path,v@TURN,method="heat")

    def test_anatomy_and_containment_still_reject(self):
        path=self.written();text=path.read_text(encoding="utf-8")
        def far(d):d["landmarks"]["wrist.L"]=(self.v.max(0)+self.H).tolist()
        with self.assertRaisesRegex(FitError,"outside body bounds: wrist.L.*wrist.L.*carried.*palm.L"):self.rebuild(self.edit(path,far))
        path.write_text(text,encoding="utf-8")
        with self.assertRaisesRegex(FitError,"containment"):self.rebuild(path,check=outside)
        self.assertIsNotNone(corrections.latest)

    def test_plain_marker_files_are_not_corrections(self):
        path=save(Path(self.dir.name)/"m.json",self.source,{"elbow.L":np.array([.3,0,.7])},np.eye(3))
        self.assertIsNone(corrections.read(path,self.source))
        points,_=load(path,self.source);self.assertEqual(list(points),["elbow.L"])
        self.assertIsNone(corrections.read(ROOT/"examples/markers/mannequin_T.adjusted.json",ROOT/"examples/mannequin_T.glb"))

    def test_wrong_model_is_refused(self):
        path=self.written();self.source.write_bytes(b"another model")
        with self.assertRaisesRegex(FitError,"different or modified input"):corrections.read(path,self.source)

    def test_bad_edits_are_explained(self):
        path=self.written();text=path.read_text(encoding="utf-8")
        def bad(pattern,change):
            path.write_text(text,encoding="utf-8")
            with self.assertRaisesRegex(FitError,pattern):corrections.read(self.edit(path,change),self.source)
        for value in ("0.3",[1,2],[1,2,"3"],[1,2,None],[1,2,True],[1,2,float("nan")]):
            bad("elbow.L.*three",lambda d:d["landmarks"].update({"elbow.L":value}))
        bad("elbow_L",lambda d:d["landmarks"].update({"elbow_L":[0,0,0]}))
        bad("written",lambda d:d["written"].pop("knee.L"))
        bad("carry",lambda d:d.update(carry="no"))
        bad("landmarks",lambda d:d.pop("landmarks"))
        bad("rotation",lambda d:d.update(rotation_matrix=None))
        bad("solution",lambda d:d.update(solution="other"))
        path.write_text(text.replace("]","",1),encoding="utf-8")
        with self.assertRaisesRegex(FitError,"line"):corrections.read(path,self.source)

    def test_windows_notepad_byte_order_mark(self):
        path=self.written();path.write_text(path.read_text(encoding="utf-8"),encoding="utf-8-sig")
        self.assertIsNotNone(corrections.read(path,self.source))
if __name__=="__main__":unittest.main()
