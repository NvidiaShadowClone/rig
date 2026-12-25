"""Find small floating specks so they cannot shift the measured body. NumPy only.

A part counts as debris only when its surface is tiny and nothing links it to
the body. Tiny parts close to the body, or joined to it through a chain of other
close parts, are kept: eyes, buttons, buckles and hair strands.
"""
from dataclasses import dataclass
import numpy as np
from seams import weld
from surface import measures

TINY=.001   # Largest debris part, as a fraction of the whole surface.
TOTAL=.05   # Above this combined fraction the specks may be the model itself.
CELL=.025   # Proximity grid, as a fraction of the size of the large parts.
# Samples in touching cells are linked: always within 1% of the body size,
# never beyond 8.7%.

@dataclass
class Debris:
    mask:np.ndarray      # One flag per input vertex.
    count:int
    area_fraction:float

def components(n,edges):
    """Smallest connected index for every vertex: union-find with whole-array steps."""
    root=np.arange(n)
    edges=np.asarray(edges).reshape(-1,2)
    while len(edges):
        pair=root[edges]
        apart=pair[:,0]!=pair[:,1]
        edges,pair=edges[apart],pair[apart]
        if not len(edges):break
        np.minimum.at(root,pair.max(1),pair.min(1))
        while True:
            jump=root[root]
            if np.array_equal(jump,root):break
            root=jump
    return root

def debris(v,e,t):
    """Debris among the parts of a mesh, or None when there is none."""
    v=np.asarray(v,float);t=np.asarray(t).reshape(-1,3)
    if not len(t) or not np.isfinite(v).all():return None
    joined=weld(v)
    root=components(len(joined.first),joined.inverse[np.asarray(e).reshape(-1,2)])
    labels,part=np.unique(root[joined.inverse],return_inverse=True)
    part=part.ravel()
    if len(labels)==1:return None
    owner=part[t[:,0]]
    area=np.bincount(owner,measures(v,t),len(labels))
    total=area.sum()
    if total<=0:return None
    large=area>TINY*total
    if large.all() or not large.any():return None
    body=v[large[part]]
    lo=body.min(0);cell=np.ptp(body,axis=0).max()*CELL
    points,source=_samples(v,t,part,owner,cell/2)
    # Clipping only merges cells that are far outside the body.
    grid=np.clip(np.floor((points-lo)/cell),-2**19,2**19-1).astype(np.int64)+2**19+1
    keys,index=np.unique(grid@STEP,return_inverse=True)
    links=[np.stack([source,index.ravel()+len(labels)],1)]
    for offset in NEIGHBOURS:
        at=np.minimum(np.searchsorted(keys,keys+offset),len(keys)-1)
        near=np.flatnonzero(keys[at]==keys+offset)
        links.append(np.stack([near,at[near]],1)+len(labels))
    group=components(len(labels)+len(keys),np.concatenate(links))[:len(labels)]
    specks=~np.isin(group,group[large])
    share=float(area[specks].sum()/total)
    if not specks.any() or share>TOTAL:return None
    return Debris(specks[part],int(specks.sum()),share)

STEP=np.array([1<<42,1<<21,1])
# One of each opposite pair of the 26 neighbours.
NEIGHBOURS=[int(k) for k in (np.stack(np.meshgrid(*[[-1,0,1]]*3),-1).reshape(-1,3)@STEP) if k>0]

def _samples(v,t,part,owner,spacing):
    """Vertices, plus points inside triangles too large for their corners to describe."""
    points=[v];source=[part]
    tri=v[t]
    for _ in range(20):
        length=np.linalg.norm(tri-np.roll(tri,-1,axis=1),axis=2)
        big=length.max(1)>spacing
        if not big.any():break
        tri,owner,longest=tri[big],owner[big],length[big].argmax(1)
        row=np.arange(len(tri))
        a,b,c=(tri[row,(longest+k)%3] for k in range(3))
        middle=(a+b)/2
        points.append(middle);source.append(owner)
        tri=np.concatenate([np.stack([a,middle,c],1),np.stack([middle,b,c],1)])
        owner=np.concatenate([owner,owner])
    return np.concatenate(points),np.concatenate(source)

def rigid(v,e,bones):
    """Give each connected part the single bone nearest to its centre."""
    joined=weld(v)
    root=components(len(joined.first),joined.inverse[np.asarray(e).reshape(-1,2)])
    _,part=np.unique(root[joined.inverse],return_inverse=True)
    part=part.ravel();size=np.bincount(part)
    centre=np.stack([np.bincount(part,v[:,k])/size for k in range(3)],1)
    distance=[]
    for b in bones:
        axis=b.tail-b.head
        along=np.clip((centre-b.head)@axis/max(axis@axis,1e-20),0,1)
        distance.append(np.linalg.norm(centre-b.head-along[:,None]*axis,axis=1))
    w=np.zeros((len(v),len(bones)),np.float32)
    w[np.arange(len(v)),np.argmin(distance,axis=0)[part]]=1
    return w

def open_edges(v,t):
    """Fraction of edges that border only one triangle, ignoring UV seams."""
    t=weld(v).inverse[np.asarray(t).reshape(-1,3)]
    e=np.sort(np.concatenate([t[:,[0,1]],t[:,[1,2]],t[:,[2,0]]]),axis=1)
    e=e[e[:,0]!=e[:,1]]
    if not len(e):return 0.
    uses=np.unique(e,axis=0,return_counts=True)[1]
    return float(np.mean(uses==1))
