"""Runs the worker inside Blender: write joints.json, edit it, run again.

blender --background --python-exit-code 1 --python tests/blender_joint_corrections.py
"""
import json,sys,tempfile
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from mesh_tools import ROOT,edges_of,load_glb,lowered_arms
import corrections,worker
from fit import FitError,fit,sampled_surface
from weights import geometry_weights

temp=tempfile.TemporaryDirectory();work=Path(temp.name)
real_rig=worker.create_rig
def stop(bones):raise FitError("stopped after the skeleton")
def job(name,source,markers=None,full=False,*extra):
    """One worker run. Without full it ends once the skeleton is accepted."""
    out=work/name;corrections.latest=None
    worker.create_rig=real_rig if full else stop
    argv=sys.argv
    sys.argv=["blender","--","--input",str(source),"--output",str(out),"--formats","glb","--rig","deform",
              "--method","geometry","--collision","off",*(("--markers",str(markers)) if markers else ()),*extra]
    try:worker.main()
    except SystemExit:pass
    finally:sys.argv=argv;worker.create_rig=real_rig
    path=out/"joints.json"
    return json.loads((out/"report.json").read_text(encoding="utf-8")),path,json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
def check(label,ok,detail=""):
    print(("ok   " if ok else "FAIL ")+label,detail,flush=True)
    if not ok:raise AssertionError(label+" "+str(detail))
def ends(report):return {b["name"]:np.array([b["head"],b["tail"]]) for b in report["skeleton"]}
def gap(a,b):return max(np.abs(a[n]-b[n]).max() for n in a) if a.keys()==b.keys() else np.inf
def edited(doc,name,change):
    doc=json.loads(json.dumps(doc));change(doc)
    path=work/name;path.write_text(json.dumps(doc),encoding="utf-8");return path

source=ROOT/"tests/fixtures/mannequin_rotated.glb"
first,path,doc=job("first",source,full=True)
check("rotated model passes",first["status"]=="PASS" and first["orientation"]["rotated"],first.get("error",""))
check("finished job has all joints",doc and len(doc["landmarks"])==24 and first["joints_file"]=="joints.json")
m=np.array(first["orientation"]["rotation_matrix"]);H=first["fit"]["height"];bones=ends(first)
check("joints are in imported coordinates",np.allclose(m@np.array(doc["landmarks"]["elbow.L"]),bones["forearm.L"][0],atol=1e-9*max(H,1)))

same,_,_=job("same",source,path)
check("unchanged file gives the same skeleton",gap(bones,ends(same))<1e-6*H,gap(bones,ends(same)))
check("unchanged file is noted",same["marker_mode"]["provided_count"]==0 and any("No joint" in w for w in same["warnings"]))

up=m.T@np.array([0,0,.005*H])
def raise_elbow(d):d["landmarks"]["elbow.L"]=(np.array(d["landmarks"]["elbow.L"])+up).tolist()
moved,_,after=job("moved",source,edited(doc,"elbow.json",raise_elbow),full=True)
check("edited elbow passes every check",moved["status"]=="PASS",moved.get("error",""))
want={n:q.copy() for n,q in bones.items()}
for n,i in (("upper_arm.L",1),("forearm.L",0),("forearm.L",1),("hand.L",0),("hand.L",1)):want[n][i]+=[0,0,.005*H]
check("elbow carries wrist and palm only",gap(want,ends(moved))<1e-6*H,gap(want,ends(moved)))
check("moved joints are reported",[x["joint"] for x in moved["joint_corrections"]["edited"]]==["elbow.L"] and [x["joint"] for x in moved["joint_corrections"]["carried"]]==["wrist.L","palm.L"])
check("corrected job writes the corrected joints",np.allclose(after["written"]["elbow.L"],np.array(doc["written"]["elbow.L"])+up,atol=1e-6*H))

def far(d):d["landmarks"]["wrist.L"]=(np.array(d["landmarks"]["wrist.L"])+m.T@np.array([0,0,H])).tolist()
bad,_,_=job("bad",source,edited(doc,"far.json",far),full=True)
check("joint outside the body is rejected",bad["status"]=="FAIL" and "wrist.L" in bad["error"] and not (work/"bad/character.glb").exists(),bad.get("error"))
wrong,_,none=job("wrong",ROOT/"examples/mannequin_T.glb",path)
check("wrong model is refused",wrong["status"]=="FAIL" and "different or modified" in wrong["error"] and none is None,wrong.get("error"))

T=ROOT/"examples/mannequin_T.glb"
plain,_,_=job("plain",T)
half=ends(plain);target=half["forearm.L"][0]+[0,0,.005*H]
partial=dict(schema=doc["schema"],coordinate_space="imported_world",source_sha256=corrections.source_digest(T),rotation_matrix=None,landmarks={"elbow.L":target.tolist()})
old,_,_=job("partial",T,edited(partial,"partial.json",lambda d:None))
half["upper_arm.L"][1]=target;half["forearm.L"][0]=target
check("old partial marker file moves its joint only",gap(half,ends(old))<1e-6*H,gap(half,ends(old)))
refused,_,kept=job("refused",T,None,True,"--hands","required")
check("rejected job with a skeleton keeps its joints",refused["status"]=="FAIL" and kept and len(kept["landmarks"])==24,refused.get("error"))

v,t=load_glb(ROOT/"examples/mannequin_A.glb");b,_=fit(v,sampled_surface(v,t))
v=lowered_arms(v,geometry_weights(v,b,edges_of(t))[0],b)
low=work/"lowered.obj"
low.write_text("".join(f"v {x:.9g} {z:.9g} {-y:.9g}\n" for x,y,z in v)+"".join("f %d %d %d\n"%tuple(f+1) for f in t),encoding="utf-8")
a,path,doc=job("lowered",low,None,False,"--method","auto")
check("lowered arms record their solution",doc and doc["solution"] in ("prior","measured","local"),a.get("error"))
again,_,redo=job("lowered_again",low,path,False,"--method","auto")
check("lowered-arm file gives the same joints",redo and max(np.abs(np.array(redo["written"][n])-doc["written"][n]).max() for n in doc["written"])<1e-6*np.ptp(v[:,2]),again.get("error"))
print("All joint correction checks passed",flush=True)
temp.cleanup()
