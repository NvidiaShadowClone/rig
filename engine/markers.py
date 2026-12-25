"""Joint landmark schema and geometric skeleton construction (NumPy only)."""
import hashlib,json
from pathlib import Path
import numpy as np
from fit import Bone,FitError

TORSO=("pelvis","waist","chest","neck_base","head_base","head_top")
SIDES=("shoulder","elbow","wrist","palm","hip","knee","ankle","ball","toe")
LANDMARKS=TORSO+tuple(f"{name}.{s}" for s in ("L","R") for name in SIDES)
LABELS={k:k.replace("_"," ").replace(".L"," · Left").replace(".R"," · Right").title() for k in LANDMARKS}
SCHEMA="vaultlabz.landmarks.v1"

def source_digest(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()

def from_bones(bones):
    b={x.name:x for x in bones}
    out={"pelvis":b["pelvis"].head,"waist":b["pelvis"].tail,"chest":b["spine"].tail,
         "neck_base":b["chest"].tail,"head_base":b["neck"].tail,"head_top":b["head"].tail}
    for s in ("L","R"):
        for k,x,end in (("shoulder","upper_arm","head"),("elbow","forearm","head"),("wrist","hand","head"),("palm","hand","tail"),("hip","thigh","head"),("knee","shin","head"),("ankle","foot","head"),("ball","toe","head"),("toe","toe","tail")):
            out[f"{k}.{s}"]=getattr(b[f"{x}.{s}"],end)
    return {k:np.array(v,dtype=float).copy() for k,v in out.items()}

def validate_rotation(matrix):
    m=np.asarray(matrix,dtype=float)
    if m.shape!=(3,3) or not np.isfinite(m).all() or not np.allclose(m@m.T,np.eye(3),atol=1e-5) or not abs(np.linalg.det(m)-1)<1e-5:
        raise FitError("Marker rotation must be a proper finite rotation")
    return m

def load(path,source):
    path=Path(path)
    if path.stat().st_size>100000:raise FitError("Marker document exceeds size limit")
    obj=json.loads(path.read_text(encoding="utf-8"))
    if obj.get("schema")!=SCHEMA or obj.get("coordinate_space")!="imported_world":raise FitError("Unsupported marker document")
    if obj.get("source_sha256")!=source_digest(source):raise FitError("Marker document belongs to a different or modified input file")
    raw=obj.get("landmarks",{})
    if not isinstance(raw,dict) or not raw:raise FitError("No marker coordinates supplied")
    if set(raw)-set(LANDMARKS):raise FitError("Unknown marker identifiers")
    points={}
    for name,value in raw.items():
        a=np.asarray(value,dtype=float)
        if a.shape!=(3,) or not np.isfinite(a).all():raise FitError("Invalid marker "+name)
        points[name]=a
    matrix=obj.get("rotation_matrix")
    return points,validate_rotation(matrix) if matrix is not None else None

def save(path,source,points,rotation=None):
    doc={"schema":SCHEMA,"coordinate_space":"imported_world","source_sha256":source_digest(source),
         "rotation_matrix":validate_rotation(rotation).tolist() if rotation is not None else None,
         "landmarks":{k:np.asarray(points[k],float).tolist() for k in LANDMARKS if k in points}}
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+".tmp")
    tmp.write_text(json.dumps(doc,indent=2,allow_nan=False),encoding="utf-8");tmp.replace(p)
    return p

def orientation_from_landmarks(p):
    def unit(v):
        n=np.linalg.norm(v)
        if n<1e-8:raise FitError("Marker orientation axes are degenerate")
        return v/n
    z=unit(p["head_top"]-p["pelvis"])
    x=unit(p["shoulder.L"]-p["shoulder.R"])
    x=unit(x-z*np.dot(z,x));y=unit(np.cross(z,x))
    return validate_rotation(np.stack((x,y,z)))

def snap_rotation(m,degrees=10):
    """Use the nearest axis-aligned rotation when hand placement explains the difference."""
    near=np.zeros((3,3))
    for i in np.argsort(-np.abs(m).max(1)):
        j=np.argmax(np.abs(m[i])*(np.abs(near).sum(0)==0));near[i,j]=np.sign(m[i,j])
    angle=np.degrees(np.arccos(np.clip((np.trace(m@near.T)-1)/2,-1,1)))
    return near if np.linalg.det(near)>0 and angle<=degrees else m

def construct(points,vertices,relaxed=False):
    """Construct 21 connected deform bones; reject incompatible marker placements."""
    missing=set(LANDMARKS)-set(points)
    if missing:raise FitError("Missing landmarks: "+", ".join(sorted(missing)))
    p={k:np.asarray(points[k],dtype=float) for k in LANDMARKS}
    v=np.asarray(vertices,float);lo,hi=v.min(0),v.max(0);H=float(hi[2]-lo[2])
    if H<=1e-8:raise FitError("Invalid body height")
    for n,q in p.items():
        if np.any(q<lo-H*.025) or np.any(q>hi+H*.025):raise FitError("Marker outside body bounds: "+n)
    if any(p[b][2]-p[a][2]<.01*H for a,b in zip(TORSO,TORSO[1:])):
        raise FitError("Torso landmarks are not in ascending anatomical order")
    if p["head_top"][2]<hi[2]-.15*H:raise FitError("Head-top marker is too low")
    center=p["pelvis"][0]
    bones=[]
    def add(n,a,b,parent,region):
        h,t=p[a],p[b];l=float(np.linalg.norm(t-h))
        if l<.009*H or l>.5*H:raise FitError("Invalid marker bone length: "+n)
        bones.append(Bone(n,h.copy(),t.copy(),parent,region))
    for i,name in enumerate(("pelvis","spine","chest","neck","head")):
        add(name,TORSO[i],TORSO[i+1],None if i==0 else ("pelvis","spine","chest","neck")[i-1],"trunk")
    ratios=[];foot_directions=[]
    for side,sgn in (("L",1),("R",-1)):
        def key(n):return n+"."+side
        for n in ("shoulder","elbow","wrist","palm","hip","knee","ankle","ball","toe"):
            if sgn*(p[key(n)][0]-center)<.005*H:raise FitError("Marker on wrong side of body: "+key(n))
        if not p[key("hip")][2]>p[key("knee")][2]+.05*H>p[key("ankle")][2]+.1*H:
            raise FitError("Leg markers must descend hip to knee to ankle")
        if p[key("ankle")][2]>lo[2]+.2*H:raise FitError("Ankle marker too high")
        if not relaxed and not sgn*(p[key("wrist")][0]-p[key("shoulder")][0])>.075*H:
            raise FitError("Arm markers do not represent an extended arm; arms must be held away from the body")
        foot_directions.append(np.sign(p[key("toe")][1]-p[key("ankle")][1]))
        for name,a,b,parent in (("thigh","hip","knee","pelvis"),("shin","knee","ankle",key("thigh")),("foot","ankle","ball",key("shin")),("toe","ball","toe",key("foot"))):
            add(key(name),key(a),key(b),parent,"leg."+side)
        add(key("clavicle"),"neck_base",key("shoulder"),"chest","arm."+side)
        for name,a,b,parent in (("upper_arm","shoulder","elbow","clavicle"),("forearm","elbow","wrist","upper_arm"),("hand","wrist","palm","forearm")):
            add(key(name),key(a),key(b),key(parent),"arm."+side)
        ratios.append([np.linalg.norm(p[key(b)]-p[key(a)]) for a,b in (("hip","knee"),("knee","ankle"),("shoulder","elbow"),("elbow","wrist"))])
    if foot_directions[0]!=foot_directions[1] or foot_directions[0]==0:raise FitError("Foot markers do not establish a consistent facing direction")
    if any(min(a,b)/max(a,b)<.55 for a,b in zip(*ratios)):raise FitError("Left/right marker limb lengths are inconsistent")
    return bones,{"height":H,"axis":"Z up, X lateral","front_axis":"+Y" if foot_directions[0]>0 else "-Y",
                   "fit_method":"marker-assisted joint placement","bone_count":21,"hand_detail":"single hand bone per side"}

def problem(points,vertices,rotation=None):
    """Why a complete marker set would be refused, or an empty string."""
    if set(points)!=set(LANDMARKS):return ""
    try:
        if rotation is None:
            m=snap_rotation(orientation_from_landmarks(points))
            points={k:m@q for k,q in points.items()};vertices=vertices@m.T
        construct(points,vertices)
    except FitError as ex:return str(ex)
    return ""
