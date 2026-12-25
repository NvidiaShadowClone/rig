"""joints.json: the fitted joints of a job, written so that one can be moved and the job run again.

It is a complete landmark document (see markers.py) with a copy of the values
that were written. Only landmarks that differ from that copy count as edited.
"""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import adaptive
from fit import FitError
from hands import extend_hands
from markers import LANDMARKS,SCHEMA,construct,from_bones,load,source_digest,validate_rotation

CHAINS=tuple(tuple(f"{n}.{s}" for n in names) for s in ("L","R")
             for names in (("shoulder","elbow","wrist","palm"),("hip","knee","ankle","ball","toe")))
HANDS=("wrist.L","palm.L","wrist.R","palm.R")
SOLUTIONS=(None,"prior","measured","local")
HELP=("Change a coordinate under landmarks, save, and run the same model with --markers and this file. "
      "Joints further down the same limb follow unless you edit them too or set carry to false. Leave written as it is.")
# Joints of the most recent skeleton, in upright coordinates. One job runs per process.
latest=None

def remember(bones,matrix,solution=None,start=None,tentative=False):
    """start: joints before finger detection moved the wrists. tentative never replaces an earlier skeleton."""
    global latest
    if tentative and latest:return
    latest=dict(points=from_bones(bones),matrix=np.array(matrix,float),solution=solution,
                start={k:start[k].copy() for k in HANDS} if start else None)

def write(folder,source):
    if latest is None:return None
    m=latest["matrix"]
    def table(points):
        rows=(f'    {json.dumps(k)}: {json.dumps((points[k]@m).tolist(),allow_nan=False)}' for k in LANDMARKS if k in points)
        return "{\n"+",\n".join(rows)+"\n  }"
    doc=dict(help=json.dumps(HELP),schema=json.dumps(SCHEMA),coordinate_space='"imported_world"',
             source_sha256=json.dumps(source_digest(source)),carry="true",landmarks=table(latest["points"]),
             written=table(latest["points"]),rotation_matrix=json.dumps(validate_rotation(m).tolist()),
             solution=json.dumps(latest["solution"]),hand_start=table(latest["start"]) if latest["start"] else "null")
    path=Path(folder)/"joints.json"
    path.write_text("{\n"+",\n".join(f'  "{k}": {v}' for k,v in doc.items())+"\n}\n",encoding="utf-8")
    return path

def _points(obj,section,names=LANDMARKS):
    raw=obj.get(section)
    if not isinstance(raw,dict):raise FitError(f"Joint file has no {section} section")
    out={}
    for name,value in raw.items():
        if name not in names:raise FitError(f"Joint file: unknown joint {name} in {section}")
        if not (isinstance(value,list) and len(value)==3 and all(type(x) in (int,float) for x in value) and np.isfinite(value).all()):
            raise FitError(f"Joint file: {name} in {section} needs three numbers, such as [0.1, 0.2, 0.3]")
        out[name]=np.array(value,float)
    return out

def read(path,source):
    """The correction in a joints.json, or None for an ordinary marker file."""
    path=Path(path)
    if path.stat().st_size>100000:raise FitError("Marker document exceeds size limit")
    try:obj=json.loads(path.read_text(encoding="utf-8-sig"))
    except ValueError as ex:raise FitError(f"Marker file {path.name} is not valid JSON: {ex}") from ex
    if not isinstance(obj,dict) or "written" not in obj:return None
    edited=_points(obj,"landmarks");old=_points(obj,"written")
    _,matrix=load(path,source)
    if set(old)!=set(LANDMARKS):raise FitError("Joint file: the written section was changed; use a fresh joints.json")
    if matrix is None:raise FitError("Joint file has no rotation_matrix; use a fresh joints.json")
    if type(obj.get("carry",True)) is not bool:raise FitError("Joint file: carry must be true or false")
    if obj.get("solution") not in SOLUTIONS:raise FitError("Joint file: unknown solution; use a fresh joints.json")
    start=None
    if obj.get("hand_start") is not None:
        start=_points(obj,"hand_start",HANDS)
        if set(start)!=set(HANDS):raise FitError("Joint file: hand_start was changed; use a fresh joints.json")
    points,moved,carried=plan(old,{**old,**edited},obj.get("carry",True))
    return SimpleNamespace(old=old,points=points,edited=moved,carried=carried,matrix=matrix,
                           solution=obj.get("solution"),start=start)

def plan(old,new,carry=True):
    """Joint positions after the edits, the edited names and the names that followed them."""
    size=np.ptp(np.array(list(old.values())),axis=0).max()
    edited=[n for n in LANDMARKS if np.abs(new[n]-old[n]).max()>1e-9*size]
    points={n:(new if n in edited else old)[n].copy() for n in LANDMARKS};carried=[]
    for chain in CHAINS if carry else ():
        offset=None
        for n in chain:
            if n in edited:offset=new[n]-old[n]
            elif offset is not None:points[n]=old[n]+offset;carried.append(n)
    return points,edited,carried

def rebuild(fix,v,t,hands,method,check,report):
    """Skeleton of a corrected file, with the solver inputs of the job that wrote it."""
    try:return _rebuild(fix,v,t,hands,method,check,report)
    except FitError as ex:
        if not fix.edited:raise
        note="edited "+", ".join(fix.edited)+("; carried "+", ".join(fix.carried) if fix.carried else "")
        raise FitError(f"{ex} ({note})") from ex

def _rebuild(fix,v,t,hands,method,check,report):
    m=fix.matrix;vv=v@m.T;height=float(np.ptp(vv[:,2]))
    def record(n):
        d=fix.points[n]-fix.old[n]
        return dict(joint=n,offset=d.tolist(),height_fraction=round(float(np.linalg.norm(d))/max(height,1e-12),5))
    report["joint_corrections"]=dict(edited=[record(n) for n in fix.edited],carried=[record(n) for n in fix.carried])
    points={n:m@q for n,q in fix.points.items()};old={n:m@q for n,q in fix.old.items()}
    lowered=fix.solution is not None;style=unit=chart=None
    if lowered:
        if hands=="required":raise FitError("This joint file is for lowered arms, which cannot be combined with required hands")
        if method=="heat":raise FitError("This joint file is for lowered arms, which cannot be combined with heat-only weights")
        info=adaptive.measure(vv)
        if info is None:raise FitError("Lowered-arm measurements could not be repeated; run without the joint file")
        style=info[0]
    def build(p):
        bones,notes=construct(p,vv,relaxed=lowered)
        if (points["toe.L"][1]-points["ankle.L"][1])*(old["toe.L"][1]-old["ankle.L"][1])<=0:
            raise FitError("Foot joints no longer point the way the character faces")
        return bones,notes
    def contained(bones,label):
        result=check(vv,t,bones,notes["height"])
        report["fit"]=notes;report["skeleton_containment"]=result
        if not result["passed"]:raise FitError(label)
        return result
    bones,notes=build(points)
    remember(bones,m,fix.solution)
    if lowered:
        notes.update(profile=style)
        if fix.solution=="prior":unit,chart=bones,vv
        else:
            chart=info[1]
            unit,_=construct({n:adaptive.to_chart(info,q) for n,q in points.items()},chart,relaxed=True)
    else:
        first={**points,**{n:m@(q+fix.points[n]-fix.old[n]) for n,q in (fix.start or {}).items()}}
        trial,found=build(first)
        report["fit"]=found
        trial=extend_hands(vv,t,trial,found,hands)
        if len(trial)>len(bones):
            table={b.name:b for b in trial}
            for s in ("L","R"):
                table["forearm."+s].tail=points["wrist."+s].copy()
                table["hand."+s].head=points["wrist."+s].copy();table["hand."+s].tail=points["palm."+s].copy()
            bones=trial
        notes=found
        remember(bones,m,start=first)
    notes["fit_method"]="corrected joint file"
    notes["manual_landmarks"]=sorted(fix.edited+fix.carried)
    containment=contained(bones,"Corrected skeleton failed bone containment")
    return SimpleNamespace(matrix=m,bones=bones,notes=notes,containment=containment,style=style,unit=unit,chart=chart)
