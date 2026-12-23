"""Bone-local weights, topology smoothing and numerical validation."""
import numpy as np

def _seed(v,bones,height):
    n=len(v); m=len(bones)
    d=np.empty((n,m),np.float32)
    for i,b in enumerate(bones):
        a=np.asarray(b.head); u=np.asarray(b.tail)-a
        t=np.clip((v-a)@u/(u@u),0,1)
        d[:,i]=np.linalg.norm(v-(a+t[:,None]*u),axis=1)
    primary=d.argmin(axis=1)
    idx={b.name:i for i,b in enumerate(bones)}
    # Permit an anatomical region and its junction bones, rather than
    # abruptly cutting off weights when the closest segment changes.
    allowed=np.eye(m,dtype=bool)
    for i,b in enumerate(bones):
        for j,c in enumerate(bones):
            if b.region==c.region: allowed[i,j]=True
            if b.region=="trunk" and (c.name.startswith(("clavicle.","upper_arm.","thigh."))): allowed[i,j]=True
            if b.region.startswith("arm.") and c.name in ("spine","chest","neck"): allowed[i,j]=True
            if b.region.startswith("leg.") and c.name in ("pelvis","spine"): allowed[i,j]=True
            if b.region.startswith("digit.") and c.name=="hand."+b.region.split(".")[1]:allowed[i,j]=True
            if b.name.startswith("hand.") and c.region.startswith("digit."+b.name.split(".")[1]+".") and ".01." in c.name:allowed[i,j]=True
    mask=allowed[primary]
    H=max(float(height) if height is not None else np.ptp(v[:,2]),1e-8)
    pelvis=next(b for b in bones if b.name=="pelvis")
    cx=pelvis.head[0]
    gate=mask.astype(np.float32)
    def smooth(x):
        q=np.clip(x,0,1)
        return q*q*(3-2*q)
    for j,b in enumerate(bones):
        side=1 if b.name.endswith(".L") else -1
        if b.name.startswith("thigh."):
            # The crotch is a shared junction. Both hips may influence the
            # center above the leg split, but opposite-side leakage fades out.
            eligible=np.array([bones[k].region.startswith("leg.") or bones[k].region=="trunk" for k in primary])
            side_gate=smooth((side*(v[:,0]-cx)+.05*H)/(.10*H))
            gate[:,j]=eligible*side_gate
        elif b.name.startswith("shin."):
            # A knee must not pull the groin.
            gate[:,j]*=1-smooth((v[:,2]-b.head[2]-.045*H)/(.07*H))
    # Finger chain masks: no skin influence from neighbouring digit chains.
    # Use a smaller distance kernel at finger scale. Hand overlap tapers
    # along the length of each identified finger.
    regions=np.array([b.region for b in bones])
    primary_regions=regions[primary]
    for j,b in enumerate(bones):
        if b.region.startswith("digit."):
            side=b.region.split(".")[1]
            chain=primary_regions==b.region
            palm=primary==idx["hand."+side]
            root=bones[idx[b.region.split(".")[2]+".01."+side]]
            axis=root.tail-root.head;axis/=np.linalg.norm(axis)
            along=(v-root.head)@axis
            if ".01." in b.name:
                gate[:,j]=np.where(chain,1.,np.where(palm,smooth((along+.022*H)/(.022*H)),0.))
            else:gate[:,j]=chain
        elif b.name.startswith("hand."):
            side=b.name.split(".")[1]
            for reg in set(primary_regions):
                if not reg.startswith("digit."+side+"."):continue
                root=bones[idx[reg.split(".")[2]+".01."+side]]
                axis=root.tail-root.head; L=np.linalg.norm(axis);axis/=L
                sel=primary_regions==reg
                along=(v[sel]-root.head)@axis
                gate[sel,j]=1-smooth((along-.25*L)/max(L*1.2,H*.006))
    mask=gate>1e-6
    scale=np.full((n,1),max(H*.022,1e-8))
    digital=np.char.startswith(primary_regions,"digit.")
    palms=np.array([bones[k].name.startswith("hand.") for k in primary])
    scale[digital]=H*.0038;scale[palms]=H*.0075
    # Distance relative to local surface thickness. Retain joint blending.
    w=np.exp(-(d*d-d.min(axis=1,keepdims=True)**2)/(2*(d.min(axis=1,keepdims=True)*.7+scale)**2))*gate
    w=normalize(w,m)
    empty=w.sum(1)<1e-8
    w[np.flatnonzero(empty),primary[empty]]=1
    mask[np.flatnonzero(empty),primary[empty]]=True
    gate[np.flatnonzero(empty),primary[empty]]=1
    return w,gate,primary

BLOCK=8192

def _rows(n):
    for start in range(0,n,BLOCK):
        yield slice(start,min(n,start+BLOCK))

def _diffuse(q,edges,gate,retention,steps):
    """Each bone has an independent neighbor sum. Normalize after all columns."""
    n=len(q)
    src=np.concatenate((edges[:,0],edges[:,1])).astype(np.intp,copy=False)
    dst=np.concatenate((edges[:,1],edges[:,0])).astype(np.intp,copy=False)
    degree=np.bincount(src,minlength=n)
    active=degree>0
    divisor=np.maximum(degree,1).astype(q.dtype)
    for step in range(1,steps+1):
        for j,col in enumerate(q.T):
            avg=np.bincount(src,weights=col[dst],minlength=n).astype(q.dtype,copy=False)
            avg/=divisor
            np.copyto(col,retention*col+(1-retention)*avg,where=active)
            col*=gate[:,j]
        sums=q.sum(axis=1,keepdims=True)
        np.divide(q,sums,out=q,where=sums>1e-12)
        q[sums[:,0]<=1e-12]=0
        yield step

def geometry_weights(v,bones,edges,iterations=5,height=None):
    height=float(height) if height is not None else np.ptp(v[:,2])
    n,m=len(v),len(bones)
    w=np.empty((n,m),np.float64)
    gate=np.empty((n,m),np.float32)
    primary=np.empty(n,np.intp)
    for sl in _rows(n):
        w[sl],gate[sl],primary[sl]=_seed(v[sl],bones,height)
    if len(edges):
        for step in _diffuse(w,edges,gate,.50,iterations):pass
    for sl in _rows(n):w[sl]=normalize(w[sl],4)
    return w,gate>1e-6,primary

def normalize(w,max_influences):
    if len(w)>BLOCK:
        out=np.empty(w.shape,dtype=np.result_type(w.dtype,np.float32))
        for sl in _rows(len(w)):out[sl]=normalize(w[sl],max_influences)
        return out
    w=np.maximum(np.nan_to_num(w,nan=0,posinf=0,neginf=0),0)
    n,m=w.shape
    if m>max_influences:
        cutoff=np.partition(w,-max_influences-1,axis=1)[:,-max_influences-1,None]
        cut=np.maximum(w-cutoff,0)
        empty=cut.sum(axis=1)<1e-12
        if np.any(empty):
            ix=np.argmax(w[empty],axis=1)
            cut[empty]=0
            cut[np.flatnonzero(empty),ix]=w[empty,ix]
        w=cut
    sums=w.sum(axis=1,keepdims=True)
    return np.divide(w,sums,out=np.zeros_like(w),where=sums>1e-12)

def sanitize(raw, fallback,mask,max_influences=4):
    raw=normalize(np.maximum(raw,0)*mask,max_influences)
    invalid=raw.sum(axis=1)<.99
    raw[invalid]=fallback[invalid]
    return normalize(raw,max_influences)

def verify(w,mask,max_influences=4):
    valid=np.isfinite(w).all()
    sums=w.sum(axis=1)
    return {"nonfinite":int(np.count_nonzero(~np.isfinite(w))),
            "unweighted":int(np.count_nonzero(sums<1e-8)),
            "bad_sums":int(np.count_nonzero(abs(sums-1)>1e-5)),
            "negative":int(np.count_nonzero(w<0)),
            "excess_influences":int(np.count_nonzero((w>0).sum(axis=1)>max_influences)),
            "outside_local_mask":int(np.count_nonzero((w>0)&~mask)),
            "finite":bool(valid)}

def smooth_series(w,edges,mask,fallback,checkpoints=(6,18)):
    """Return snapshots from a single diffusion, never feed pruned weights back."""
    q=w.copy()
    if not len(edges):
        for step in checkpoints:yield step,q.copy()
        return
    for step in _diffuse(q,edges,mask,.55,max(checkpoints)):
        if step in checkpoints:
            result=np.empty_like(q)
            for sl in _rows(len(q)):result[sl]=sanitize(q[sl],fallback[sl],mask[sl])
            yield step,result

def smooth_candidate(w,edges,mask,fallback,iterations):
    if iterations<1:return sanitize(w,fallback,mask)
    return next(smooth_series(w,edges,mask,fallback,(iterations,)))[1]
