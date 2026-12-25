"""Infer an upright frame from leg separation; warp a lowered-arm prior by body measurements."""
import numpy as np
import relaxed
from markers import construct,from_bones
from fit import FitError

def frames(v,rotate=True):
    yield np.eye(3)
    if not rotate:return
    # Try each plausible vertical axis, including upside-down imports.
    span=np.ptp(v,axis=0)
    for axis in np.argsort(-span):
        h=span[axis]
        if h<.68*span.max() or h<1e-8:continue
        for sign in (1,-1):
            up=sign*np.eye(3)[axis]
            z=v@up;z=(z-z.min())/h
            leg=v[(z>.095)&(z<.235)]
            foot=v[z<.055]
            if min(len(leg),len(foot))<10:continue
            q=leg-leg.mean(0);q-=np.outer(q@up,up)
            eig,basis=np.linalg.eigh(q.T@q)
            if eig[-1]<1.45*eig[-2]:continue
            lateral=basis[:,-1]
            # Refine using separate calf centers to reduce the effect of uneven tessellation.
            for _ in range(3):
                d=q@lateral
                left,right=q[d>0],q[d<=0]
                if min(len(left),len(right))<4:break
                line=np.median(left,0)-np.median(right,0)
                if np.linalg.norm(line)<.04*h:break
                lateral=line/np.linalg.norm(line)
            back=np.cross(up,lateral)
            if np.median(foot@back)>np.median(leg@back):back=-back;lateral=-lateral
            matrix=np.stack([lateral,back,up])
            if np.linalg.norm(matrix-np.eye(3))>.001:yield matrix

def measure(v):
    lo=v.min(0);size=np.ptp(v,axis=0);h=size[2]
    if h<=0 or not (.20<size[0]/h<.69 and .09<size[1]/h<.48):return
    center=lo+size*[.5,.5,0]
    p=(v-center)/h
    x,y,z=p.T
    calves=p[(z>.10)&(z<.22)]
    soles=p[z<.06]
    if min(len(calves),len(soles))<10:return
    if np.median(soles[:,1])>np.median(calves[:,1])+.005:return
    if min((calves[:,0]<-.02).sum(),(calves[:,0]>.02).sum())<5:return
    if np.percentile(abs(calves[:,0]),15)<.009:return
    # Narrowest cross-section between shoulders and cranium.
    cuts=[]
    for level in np.arange(.62,.895,.01):
        band=abs(x[abs(z-level)<.012])
        if len(band)>8:cuts.append((np.percentile(band,85),level))
    if not cuts:return
    neck_width,neck=min(cuts)
    top=abs(x[(z>.90)&(z<.965)])
    if len(top)<8:return
    small=np.percentile(top,95)>.57*np.percentile(abs(x),99) and neck<.8
    style='stylized' if small else 'equipped'
    reference=.70 if small else .86
    if not small:
        # Bulky collars can hide the neck. Locate the shoulder taper instead.
        width=np.percentile(abs(x),99.5)
        shoulder=next((a for w,a in cuts if a>.68 and w<.47*width),.82)
        neck=np.clip(shoulder+.07,.79,.9)
    if abs(neck-reference)>.115:return
    scale=size/h
    scale[:2]/=[.334134,.27627] if small else [.46544,.30369]
    scale[2]=1
    canonical=p/scale
    ends=[]
    for sign in (1,-1):
        side=z[(sign*x>.389*size[0]/h)&(z<.65)]
        if len(side)<10:return
        ends.append(np.percentile(side,2))
    hand=float(np.mean(ends))
    target=.302 if small else .435
    if abs(hand-target)>.095 or abs(ends[0]-ends[1])>.095:return
    canonical[:,2]=np.interp(z,[0,hand,neck,1],[0,target,reference,1])
    return style,canonical,center,h,scale,neck,reference,hand,target

def fit(info,v,refine=False):
    style,p,center,h,scale,neck,ref,hand,target=info
    prior,_=relaxed.landmarks(p,style)
    points=from_bones(prior)
    if refine:
        # Project limb landmarks toward local surface centers on each side.
        for key,point in points.items():
            name=key.split('.')[0]
            if name not in ('wrist','elbow','palm','knee','ankle','shoulder'):continue
            band=p[(abs(p[:,2]-point[2])<.018)&(abs(p[:,0]-point[0])<.045)&(abs(p[:,1]-point[1])<.07)]
            if len(band)<8:continue
            middle=np.percentile(band[:,:2],[8,92],axis=0).mean(0)
            point[:2]+=np.clip(middle-point[:2],-.017,.017)*.8
    unit,_=construct(points,p,relaxed=True)
    for name,q in points.items():
        q[2]=np.interp(q[2],[0,target,ref,1],[0,hand,neck,1])
        points[name]=center+h*scale*q
    bones,notes=construct(points,v,relaxed=True)
    notes.update(fit_method='Measured lowered arms',profile=style,neck_fraction=float(neck),
                 width_scale=float(scale[0]),depth_scale=float(scale[1]),hand_fraction=hand,local_refinement=refine)
    return bones,notes,unit

def to_chart(info,q):
    """Inverse of the warp in fit: a body point in the canonical space of measure."""
    _,_,center,h,scale,neck,ref,hand,target=info
    q=(q-center)/(h*scale)
    q[2]=np.interp(q[2],[0,hand,neck,1],[0,target,ref,1])
    return q
