"""Deterministic humanoid fitting for separated-limb upright T/A meshes."""
from dataclasses import dataclass
import numpy as np

class FitError(ValueError):
    pass

@dataclass
class Bone:
    name: str
    head: np.ndarray
    tail: np.ndarray
    parent: str | None
    region: str

def sampled_surface(vertices, triangles, count=60000):
    """Area-weighted, reproducible sampling, avoiding density bias."""
    if not len(triangles):
        return vertices
    a=np.empty(len(triangles),dtype=float)
    for i in range(0,len(triangles),16384):
        t=vertices[triangles[i:i+16384]]
        a[i:i+len(t)]=np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)
    if a.sum() <= 1e-12:
        raise FitError("Mesh has no usable surface area")
    rng = np.random.default_rng(42)
    pick = vertices[triangles[rng.choice(len(a), min(count,max(12000,len(vertices)*4)), p=a/a.sum())]]
    r = rng.random((len(pick),2))
    r[r.sum(axis=1)>1] = 1-r[r.sum(axis=1)>1]
    return pick[:,0]+r[:,0,None]*(pick[:,1]-pick[:,0])+r[:,1,None]*(pick[:,2]-pick[:,0])

def set_bends(bones,H,front,keep=()):
    """Give knees a slight forward and elbows a slight backward rest bend.

    IK bends a limb the way it already leans, and slice noise can lean it either
    way. Joints in keep stay put; those that lean wrong are returned second."""
    table={b.name:b for b in bones};moved=[];wrong=[]
    for joint,up,low,aim,size in (("knee","thigh","shin",front,.01),("elbow","upper_arm","forearm",-front,.005)):
        for s in ("L","R"):
            upper,lower=table[f"{up}.{s}"],table[f"{low}.{s}"]
            a,b,c=upper.head,lower.head,lower.tail
            line=(c-a)/max(np.linalg.norm(c-a),1e-12)
            want=np.array([0.,aim,0.]);want-=line*(want@line)
            if np.linalg.norm(want)<.1:continue
            want/=np.linalg.norm(want)
            lean=(b-a)-line*((b-a)@line);n=np.linalg.norm(lean)
            if n>.001*H and lean@want>.5*n:continue
            if f"{joint}.{s}" in keep:wrong.append(f"{joint}.{s}");continue
            p=b-lean+want*size*H
            upper.tail=p.copy();lower.head=p.copy();moved.append(f"{joint}.{s}")
    return moved,wrong

def fit(vertices, surface):
    v=np.asarray(vertices,dtype=float)
    s=np.asarray(surface,dtype=float)
    if len(v)<100 or not np.isfinite(v).all():
        raise FitError("Expected a finite humanoid mesh with at least 100 vertices")
    lo,hi=v.min(axis=0),v.max(axis=0)
    H=hi[2]-lo[2]
    if H<=1e-8 or (hi[0]-lo[0])/H<.40 or (hi[0]-lo[0])/H>1.6 or (hi[1]-lo[1])/H>.65:
        raise FitError("Expected an upright Z-up humanoid with arms extended to the sides")
    s=(s-np.array([0,0,lo[2]]))/H
    middle=s[(s[:,2]>.51)&(s[:,2]<.68)]
    if len(middle)<120:
        raise FitError("Torso could not be detected")
    cx=float(np.median(middle[:,0]))
    core=middle[np.abs(middle[:,0]-cx)<.14]
    if len(core)<100:
        raise FitError("Central torso could not be detected")
    cy=float(np.median(core[:,1]))
    s[:,:2]-=[cx,cy]
    origin=np.array([cx*H,cy*H,lo[2]])
    raw=(v-origin)/H
    notes={"height":float(H),"axis":"Z up, X lateral","fit_method":"area sampled slices",
           "hand_detail":"single rigid hand bone per side; no individual finger rig"}
    def slab(z,w=.025,mask=None):
        q=(np.abs(s[:,2]-z)<w)
        if mask is not None: q &= mask
        p=s[q]
        if len(p)<35: raise FitError(f"Insufficient surface near height {z:.3f}")
        return p
    def spine(z):
        p=slab(z,.025,np.abs(s[:,0])<.11)
        return np.array([0.,np.mean(np.percentile(p[:,1],[10,90])),z])
    def point(z): return spine(z)
    bones=[]
    def add(n,h,t,p,region):
        h,t=np.asarray(h),np.asarray(t)
        if np.linalg.norm(h-t)<.012: raise FitError("Bone too short: "+n)
        bones.append(Bone(n,origin+H*h,origin+H*t,p,region))
    # Estimate head/neck and trunk centers from bounded slices.
    pelvis,waist,chest,shoulders,neck,head = [point(z) for z in (.515,.60,.715,.805,.865,.975)]
    add("pelvis",pelvis,waist,None,"trunk")
    add("spine",waist,chest,"pelvis","trunk")
    add("chest",chest,shoulders,"spine","trunk")
    add("neck",shoulders,neck,"chest","trunk")
    add("head",neck,head,"neck","trunk")
    limb_measure={}
    for sign,side in [(1,"L"),(-1,"R")]:
        lat=sign*s[:,0]
        # Leg centers must be spatially separated at ankle and knee.
        def leg(z):
            p=slab(z,.035,lat>.014)
            if len(p)<45: raise FitError("Missing leg "+side)
            return np.array([np.median(p[:,0]),np.mean(np.percentile(p[:,1],[10,90])),z]),p
        ankle,ap=leg(.075); knee,kp=leg(.285); hip,hp=leg(.475)
        hip[2]=.515
        if sign*ankle[0]<.027 or sign*knee[0]<.027:
            raise FitError("Leg separation could not be established")
        # Foot direction from toe extension relative to ankle.
        f=slab(.035,.035,lat>.014)
        ylo,yhi=np.percentile(f[:,1],[4,96])
        dmin,dmax=abs(ylo-ankle[1]),abs(yhi-ankle[1])
        front=1 if dmax>dmin else -1
        endy=yhi if front==1 else ylo
        ball=ankle.copy(); ball[1]=ankle[1]+.68*(endy-ankle[1]); ball[2]=.032
        toe=ball.copy(); toe[1]=endy; toe[2]=.025
        if np.linalg.norm(toe-ball)<.012:
            raise FitError("Foot extension too short or missing")
        add("thigh."+side,hip,knee,"pelvis","leg."+side)
        add("shin."+side,knee,ankle,"thigh."+side,"leg."+side)
        add("foot."+side,ankle,ball,"shin."+side,"leg."+side)
        add("toe."+side,ball,toe,"foot."+side,"leg."+side)
        # Fit lateral arm using occupied surface slices. Works on T and moderate A poses.
        high=s[(s[:,2]>.45)&(lat>.12)]
        if len(high)<180: raise FitError("Arm not extended: "+side)
        extent=float(np.percentile(sign*high[:,0],99.6))
        sh_x=max(.095,min(.17,extent*.27))
        if extent-sh_x<.125: raise FitError("Arm span too small: "+side)
        def arm(frac):
            x=sh_x+(extent-sh_x)*frac
            width=max(.014,(extent-sh_x)*.06)
            p=s[(np.abs(lat-x)<width)&(s[:,2]>.44)&(s[:,2]<.92)]
            if len(p)<40: raise FitError("Arm slice missing: "+side)
            # Remove points far below upper arm from skirt or dangling layers.
            if frac<.2:
                p=p[p[:,2]>np.percentile(p[:,2],45)]
            return np.array([sign*x,np.mean(np.percentile(p[:,1],[10,90])),np.mean(np.percentile(p[:,2],[10,90]))])
        shoulder=arm(.04); elbow=arm(.45); wrist=arm(.79); palm=arm(.95)
        if shoulder[2]<.67 or elbow[2]<.49 or wrist[2]<.46 or shoulder[2]<wrist[2]-.10:
            raise FitError("Unsupported arm pose: "+side)
        if min(np.linalg.norm(elbow-shoulder),np.linalg.norm(wrist-elbow))<.05:
            raise FitError("Arm joint spacing invalid: "+side)
        add("clavicle."+side,shoulders,shoulder,"chest","arm."+side)
        add("upper_arm."+side,shoulder,elbow,"clavicle."+side,"arm."+side)
        add("forearm."+side,elbow,wrist,"upper_arm."+side,"arm."+side)
        add("hand."+side,wrist,palm,"forearm."+side,"arm."+side)
        limb_measure[side]=(extent,front,np.linalg.norm(knee-hip),np.linalg.norm(wrist-elbow))
    l,r=limb_measure["L"],limb_measure["R"]
    if l[1]!=r[1]:
        raise FitError("Feet point in inconsistent directions")
    for i in (0,2,3):
        if min(l[i],r[i])/max(l[i],r[i])<.63:
            raise FitError("Excessive left/right limb asymmetry")
    # Detect fused legs using a central gap at mid-shin/knee.
    gap=s[(s[:,2]>.13)&(s[:,2]<.36)&(np.abs(s[:,0])<.015)]
    lower=s[(s[:,2]>.13)&(s[:,2]<.36)]
    if len(gap)>max(20,.04*len(lower)):
        raise FitError("Legs appear fused or insufficiently separated")
    notes["front_axis"]="+"+ "Y" if l[1]==1 else "-Y"
    notes["bone_count"]=len(bones)
    return bones,notes
