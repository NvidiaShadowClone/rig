"""Skin weights for clothing and other separate layers. NumPy only.

Copy weights from the closest point on the body surface where that match can be
trusted (near, and facing the same way), then spread them over the layer mesh.
The match-then-fill idea is from Abdrashitov et al., "Robust Skin Weights
Transfer via Weight Inpainting" (SIGGRAPH Asia 2023). This version fills with a
plain harmonic solve: weights stay between 0 and 1 and do not depend on units.
"""
import numpy as np
from fit import FitError
from weights import geometry_weights, normalize, sanitize

NEAR=.05      # of body height: farther matches are not trusted
FAR=.15       # of body height: beyond this a vertex does not belong to the body
AGREE=np.cos(np.radians(35))
FOLD=.25      # normals along an edge that differ more than this split a layer's sides
LEAF,QUERIES,BATCH=16,64,64

def _dot(a,b):return np.einsum("ij,ij->i",a,b)

def on_triangles(p,a,b,c):
    """Squared distance and barycentric coordinates of the closest point, row by row."""
    ab,ac,ap=b-a,c-a,p-a
    aa,bb,cc,pb,pc=_dot(ab,ab),_dot(ab,ac),_dot(ac,ac),_dot(ap,ab),_dot(ap,ac)
    den=aa*cc-bb*bb
    ok=den>1e-12*aa*cc
    den=np.where(ok,den,1)
    v=(cc*pb-bb*pc)/den;w=(aa*pc-bb*pb)/den
    bary=np.stack((1-v-w,v,w),1)
    inside=ok&(bary>=0).all(1)
    best=np.where(inside,((ap-v[:,None]*ab-w[:,None]*ac)**2).sum(1),np.inf)
    for i,j,x,y in ((0,1,a,b),(1,2,b,c),(2,0,c,a)):
        edge=y-x
        s=np.clip(_dot(p-x,edge)/np.maximum(_dot(edge,edge),1e-300),0,1)
        d=((p-x-s[:,None]*edge)**2).sum(1)
        hit=~inside&(d<best)
        best[hit]=d[hit];bary[hit]=0
        bary[hit,i]=1-s[hit];bary[hit,j]=s[hit]
    return best,bary

def _curve(p,low,size):
    """Morton order, so that neighbors in the list are neighbors in space."""
    q=np.clip((p-low)/size*1023,0,1023).astype(np.int64)
    key=np.zeros(len(p),np.int64)
    for bit in range(10):
        for axis in range(3):key|=((q[:,axis]>>bit)&1)<<(3*bit+axis)
    return np.argsort(key,kind="stable")

def _search(p,lo,hi,measure,k,limit):
    """Exact k nearest boxed items. Loops over blocks of queries, never over vertices."""
    low=lo.min(0);size=max((hi.max(0)-low).max(),1e-30)
    order=_curve((lo+hi)/2,low,size)
    starts=np.arange(0,len(order),LEAF)
    leaf_lo=np.minimum.reduceat(lo[order],starts);leaf_hi=np.maximum.reduceat(hi[order],starts)
    middle=(leaf_lo+leaf_hi)/2
    items=np.full(len(starts)*LEAF,-1);items[:len(order)]=order;items=items.reshape(-1,LEAF)
    index=np.full((len(p),k),-1);dist=np.full((len(p),k),float(limit)**2)
    queue=_curve(p,low,size)
    for start in range(0,len(p),QUERIES):
        rows=queue[start:start+QUERIES];q=p[rows]
        found,best=index[rows],dist[rows]
        def visit(leaves):
            gap=(np.maximum(np.maximum(leaf_lo[leaves]-q[:,None],q[:,None]-leaf_hi[leaves]),0)**2).sum(2)
            r,l=np.nonzero(gap<best[:,-1:])
            if not len(r):return
            item=items[leaves[l]];r=np.repeat(r,LEAF);item=item.ravel()
            r,item=r[item>=0],item[item>=0]
            r=np.concatenate((np.repeat(np.arange(len(q)),k),r))
            d=np.concatenate((best.ravel(),measure(q[r[len(q)*k:]],item)))
            item=np.concatenate((found.ravel(),item))
            rank=np.lexsort((d,r));first=np.searchsorted(r[rank],np.arange(len(q)))
            take=rank[first[:,None]+np.arange(k)]
            found[:],best[:]=item[take],d[take]
        # A few leaves near the middle give a bound that rules out nearly all others.
        near=((middle-(q.min(0)+q.max(0))/2)**2).sum(1)
        seeds=np.argpartition(near,3)[:4] if len(near)>4 else np.arange(len(near))
        visit(seeds)
        gap=(np.maximum(np.maximum(leaf_lo-q.max(0),q.min(0)-leaf_hi),0)**2).sum(1)
        gap[seeds]=np.inf
        rest=np.flatnonzero(gap<best[:,-1].max())
        rest=rest[np.argsort(gap[rest])]
        for first in range(0,len(rest),BATCH):visit(rest[first:first+BATCH])
        index[rows],dist[rows]=found,best
    return index,np.where(index<0,np.inf,np.sqrt(dist))

def closest(p,v,t,limit=np.inf):
    """Closest triangle (-1 if none within limit), barycentric coordinates and distance."""
    a,b,c=(v[t[:,i]] for i in range(3))
    index,d=_search(p,np.minimum(np.minimum(a,b),c),np.maximum(np.maximum(a,b),c),
                    lambda q,i:on_triangles(q,a[i],b[i],c[i])[0],1,limit)
    index=index[:,0]
    bary=on_triangles(p,a[index],b[index],c[index])[1]
    return index,bary,d[:,0]

def nearest(p,v,k):
    return _search(p,v,v,lambda q,i:((q-v[i])**2).sum(1),min(k,len(v)),np.inf)

def nearest_weights(p,body_v,body_w,height):
    """Distance-weighted mix of the four nearest body vertices, ignoring orientation."""
    index,d=nearest(p,body_v,4)
    f=1/np.maximum(d,height*.0001)**2
    f/=f.sum(1,keepdims=True)
    return np.einsum("ij,ijk->ik",f,body_w[index])

def normals(v,t):
    """Area-weighted vertex normals, zero where undefined. Back-to-back copies of a face count once."""
    out=np.zeros_like(v)
    if not len(t):return out
    t=t[np.unique(np.sort(t,1),axis=0,return_index=True)[1]]
    n=np.cross(v[t[:,1]]-v[t[:,0]],v[t[:,2]]-v[t[:,0]])
    for axis in range(3):out[:,axis]=np.bincount(t.ravel(),np.repeat(n[:,axis],3),len(v))
    area=np.bincount(t.ravel(),np.repeat(np.sqrt(_dot(n,n)),3),len(v))
    length=np.sqrt(_dot(out,out))
    return np.divide(out,length[:,None],out=np.zeros_like(out),where=(length>1e-3*area)[:,None])

def islands(n,edges):
    """Connected component number for each vertex."""
    label=np.arange(n)
    a,b=edges.T
    while True:
        x,y=label[a],label[b]
        if (x==y).all():return np.unique(label,return_inverse=True)[1].ravel()
        low=np.minimum(x,y)
        np.minimum.at(label,x,low);np.minimum.at(label,y,low)
        while True:
            up=label[label]
            if (up==label).all():break
            label=up

def match(v,edges,normal,facing,close):
    """Which near vertices to trust, and which of those face the other way.

    Between two legs, the outside of one trouser leg can lie closest to the other
    leg, and its normal then points against that leg's. The lining of a jacket looks
    the same locally, as does cloth modelled inside out. So flipped matches count
    only on a smooth side of the layer where most near vertices are flipped.
    """
    front,back=close&(facing>=AGREE),close&(facing<=-AGREE)
    same=_dot(normal[edges[:,0]],normal[edges[:,1]])>FOLD
    side=islands(len(v),edges[same])
    flipped=(np.bincount(side,back)>np.bincount(side,front))[side]
    unknown=close&~normal.any(1)   # loose points and wires have no direction
    return unknown|np.where(flipped,back,front),flipped&back

def _cotangents(v,t,edges):
    """Edge weights that make the fill independent of triangle density."""
    n=len(v);w=np.zeros(len(edges))
    if not len(t):return w+1
    key=edges.min(1).astype(np.int64)*n+edges.max(1)
    order=np.argsort(key);key=key[order]
    for k in range(3):
        o,i,j=t[:,k],t[:,(k+1)%3],t[:,(k+2)%3]
        a,b=v[i]-v[o],v[j]-v[o];area=np.cross(a,b)
        cot=_dot(a,b)/np.maximum(np.sqrt(_dot(area,area)),1e-300)
        want=np.minimum(i,j).astype(np.int64)*n+np.maximum(i,j)
        at=np.minimum(np.searchsorted(key,want),len(key)-1);hit=key[at]==want
        w+=np.bincount(order[at[hit]],np.clip(cot[hit],-1e3,1e3),len(edges))
    # Wide, thin triangles give negative or huge values.
    return np.clip(np.where(w==0,1,w),1e-2,1e2)

def fill(v,t,edges,w,fixed,free,tolerance=1e-4,steps=2000):
    """Solve Laplace's equation for the free rows with conjugate gradients."""
    keep=(free[edges]).any(1)&(fixed|free)[edges].all(1)
    e=edges[keep];c=_cotangents(v,t,edges)[keep]
    src=np.concatenate((e[:,0],e[:,1]));dst=np.concatenate((e[:,1],e[:,0]));c=np.concatenate((c,c))
    rows=np.flatnonzero(free);local=np.full(len(v),-1);local[rows]=np.arange(len(rows))
    use=free[src];src,dst,c=local[src[use]],dst[use],c[use]
    diagonal=np.bincount(src,c,len(rows))
    known=fixed[dst]
    border=np.unique(dst[known]);bones=np.flatnonzero(w[border].any(0))
    inner=~known;i,j,ci=src[inner],local[dst[inner]],c[inner]
    out=np.zeros((len(rows),w.shape[1]));worst=0.
    for bone in bones:
        b=np.bincount(src[known],c[known]*w[dst[known],bone],len(rows))
        x=np.full(len(rows),w[border,bone].mean())
        r=b-diagonal*x+np.bincount(i,ci*x[j],len(rows))
        z=r/diagonal;p=z.copy();rz=r@z
        # Error scale for a weight of one everywhere, so tiny bones do not stall the solve.
        stop=diagonal.sum()*tolerance**2*1e-4
        for _ in range(steps):
            if rz<=stop:break
            q=diagonal*p-np.bincount(i,ci*p[j],len(rows))
            step=rz/(p@q);x+=step*p;r-=step*q
            z=r/diagonal;new=r@z;p=z+new/rz*p;rz=new
        worst=max(worst,float(np.sqrt(rz/stop)))
        out[:,bone]=x
    w=w.copy();w[rows]=normalize(out,out.shape[1])
    return w,worst<=1

def transfer(body_v,body_t,body_w,v,t,bones,edges,height):
    """Weights, allowed-bone mask and counts for one layer. All inputs have seam copies joined."""
    edges=np.asarray(edges).reshape(-1,2);t=t[(t[:,0]!=t[:,1])&(t[:,1]!=t[:,2])&(t[:,0]!=t[:,2])]
    n=normals(v,t);body_n=normals(body_v,body_t)
    a,b,c=(body_v[body_t[:,i]] for i in range(3))
    face=body_t[np.cross(b-a,c-a).any(1)]
    index,bary,d=closest(v,body_v,face,FAR*height)
    far=int(np.count_nonzero(index<0))
    if far>max(5,.02*len(v)):
        raise FitError("Separate mesh contains too many vertices far from the body")
    corners=face[index]
    facing=_dot(n,np.einsum("ij,ijk->ik",bary,body_n[corners]))
    length=np.linalg.norm(np.einsum("ij,ijk->ik",bary,body_n[corners]),axis=1)
    trusted,flipped=match(v,edges,n,facing/np.maximum(length,1e-12),d<=NEAR*height)
    # One stray match must not decide the weights of a whole piece.
    part=islands(len(v),edges);size=np.bincount(part)
    solid=(np.bincount(part,trusted)>=np.maximum(.01*size,1))[part]
    trusted&=solid;flipped&=trusted
    w=np.zeros((len(v),body_w.shape[1]))
    w[trusted]=np.einsum("ij,ijk->ik",bary[trusted],body_w[corners[trusted]])
    free=solid&~trusted;settled=True
    if free.any():w,settled=fill(v,t,edges,w,trusted,free)
    w=normalize(w,4)
    # Matched weights already passed the body's own local mask. Testing them against the
    # layer's nearest bone would give a sleeve beside the torso back to the torso.
    mask=w>0
    lost=~solid
    if lost.any():
        g,local,_=geometry_weights(v,bones,edges,height=height)
        w[lost]=sanitize(nearest_weights(v[lost],body_v,body_w,height),g[lost],local[lost])
        mask[lost]=local[lost]
    return w,mask,{"vertices":len(v),"components":len(size),"confident":int(trusted.sum()),"flipped":int(flipped.sum()),
                   "filled":int(free.sum()),"fallback":int(lost.sum()),"far":far,"fill_converged":bool(settled)}
