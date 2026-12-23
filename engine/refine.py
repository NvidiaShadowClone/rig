"""Local, strain-driven smoothing on the original edge graph."""
import numpy as np
from weights import normalize
from surface import measures

def strain_map(n,edges,stretch):
    # Full influence at 2x extension, with a continuous transition.
    activation=np.clip((stretch-1.18)/.82,0.,1.)
    out=np.zeros(n,np.float32)
    np.maximum.at(out,edges[:,0],activation)
    np.maximum.at(out,edges[:,1],activation)
    return out

def proposal(v,e,w,mask,strain,steps=12):
    """Smooth only active patches. Protect isolated vertices and region masks."""
    out=w.copy()
    if not len(e) or not strain.any():return out
    n=len(w)
    a,b=e.T
    # Taper the patch boundary over eight rings rather than cutting it abruptly.
    strength=strain.copy()
    for _ in range(8):
        prev=strength*.92
        np.maximum.at(strength,a,prev[b])
        np.maximum.at(strength,b,prev[a])
    active=np.flatnonzero(strength>.001)
    lengths=measures(v,e)
    scale=max(1e-10,float(np.median(lengths)))
    coeff=(scale/np.maximum(lengths,scale*.08))**2
    dst=np.r_[a,b].astype(np.intp)
    src=np.r_[b,a].astype(np.intp)
    use=strength[dst]>.001
    dst=dst[use];src=src[use]
    coeff=np.tile(coeff,2)[use]
    degree=np.maximum(np.bincount(dst,weights=coeff,minlength=n),1e-15)
    alpha=.56*strength[active]
    for _ in range(steps):
        for j,col in enumerate(out.T):
            mean=np.bincount(dst,weights=coeff*col[src],minlength=n)[active]/degree[active]
            col[active]+=alpha*(mean-col[active])
        for start in range(0,len(active),8192):
            idx=active[start:start+8192]
            z=out[idx]*mask[idx]
            sums=z.sum(axis=1,keepdims=True)
            out[idx]=np.divide(z,sums,out=w[idx].copy(),where=sums>1e-9)
    for start in range(0,len(active),8192):
        idx=active[start:start+8192]
        change=out[idx]-w[idx]
        # Bound the total weight transferred from any vertex.
        factor=np.minimum(1.,.36/np.maximum(np.abs(change).sum(1,keepdims=True),1e-12))
        out[idx]=normalize(w[idx]+change*factor,4)
    return out

def summarize(records):
    return {'peak':max(x['max_stretch'] for x in records),
            'p99':max(x['p99_stretch'] for x in records),
            'collapse':max(x['collapsed_fraction'] for x in records)}

def protect(w,trial,edges,peak,limit):
    """Restore original weights around risky edges with a gradual transition."""
    distance=np.full(len(w),16,np.int32)
    distance[edges[peak>limit*.9]]=0
    a,b=edges.T
    for _ in range(16):
        nxt=distance+1
        np.minimum.at(distance,a,nxt[b])
        np.minimum.at(distance,b,nxt[a])
    t=np.clip((distance-4)/12.,0.,1.).astype(np.float32)
    t=t*t*(3-2*t)
    out=w.copy()
    for start in range(0,len(w),8192):
        ix=slice(start,start+8192)
        out[ix]=normalize(w[ix]+(trial[ix]-w[ix])*t[ix,None],4)
    return out
