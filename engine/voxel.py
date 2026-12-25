"""Bone weights from distances measured through the inside of the body. NumPy only.

Follows the idea of geodesic voxel binding (Dionne and de Lasa, SCA 2013): fill
the body with voxels, then measure from each bone along paths that stay inside.
A hand resting near a thigh is close in a straight line but far through the body.
The hole capping, distance correction and falloff below are our own choices.
"""
import numpy as np

RESOLUTION=160   # voxels along the longest side of the body
POWER=4.         # falloff: weight = distance to the power of -POWER
REACH=.5         # ignore bones farther away than this part of the longest side
MAX_CELLS=300000 # use larger voxels when a bulky body would need more than this
STEPS=[(i,j,k) for i in (-1,0,1) for j in (-1,0,1) for k in (-1,0,1) if (i,j,k)!=(0,0,0)]

class VoxelError(ValueError):pass

def cap_holes(v,t):
    """Close every open border with a fan to its centre. Returns vertices, triangles, holes."""
    t=t[(t[:,0]!=t[:,1])&(t[:,1]!=t[:,2])&(t[:,2]!=t[:,0])]
    e=np.sort(np.concatenate((t[:,:2],t[:,1:],t[:,[2,0]])),axis=1)
    e,count=np.unique(e,axis=0,return_counts=True)
    e=e[count==1]
    if not len(e):return v,t,0
    parent={}
    def root(a):
        while parent.setdefault(a,a)!=a:
            parent[a]=parent[parent[a]];a=parent[a]
        return a
    for a,b in e.tolist():parent[root(a)]=root(b)
    _,hole=np.unique([root(a) for a in e[:,0].tolist()],return_inverse=True)
    n=int(hole.max())+1
    size=np.bincount(hole,minlength=n)
    middle=v[e].mean(axis=1)
    centre=np.stack([np.bincount(hole,weights=middle[:,k],minlength=n)/size for k in range(3)],axis=1)
    return np.vstack((v,centre)),np.vstack((t,np.column_stack((e,len(v)+hole)))),n

def surface_cells(v,t,origin,h,shape):
    """Mark every voxel on the surface by halving triangles until they are small.

    With no side longer than .8 voxel, every surface point is within half a voxel
    of a corner, so a fill that moves through voxel faces cannot leak.
    """
    solid=np.zeros(shape,bool)
    def mark(p):solid[tuple(((p-origin)/h).astype(np.intp).T)]=True
    for start in range(0,len(t),20000):
        queue=[v[t[start:start+20000]]]
        mark(queue[0].reshape(-1,3))
        while queue:
            tri=queue.pop()
            sides=((tri-np.roll(tri,-1,axis=1))**2).sum(axis=2)
            k=sides.argmax(axis=1);rows=np.arange(len(tri))
            big=sides[rows,k]>(.8*h)**2
            if not big.any():continue
            tri=tri[big];k=k[big];rows=rows[:len(tri)]
            a,b,c=tri[rows,k],tri[rows,(k+1)%3],tri[rows,(k+2)%3]
            mid=(a+b)/2
            mark(mid)
            halves=np.concatenate((np.stack((a,mid,c),axis=1),np.stack((mid,b,c),axis=1)))
            queue.extend(halves[i:i+100000] for i in range(0,len(halves),100000))
    return solid

def fill_outside(surface):
    """Flood from the grid border through voxel faces, one whole straight run at a time."""
    runs=[]
    for axis in range(3):
        free=np.moveaxis(~surface,axis,2)
        first=free.copy();first[:,:,1:]&=~free[:,:,:-1]
        runs.append(np.cumsum(first.ravel(),dtype=np.int32).reshape(free.shape))
    outside=np.zeros(surface.shape,bool)
    for s in ((0,),(-1,),(slice(None),0),(slice(None),-1),(slice(None),slice(None),0),(slice(None),slice(None),-1)):outside[s]=True
    outside&=~surface
    count=-1
    while count!=(total:=np.count_nonzero(outside)):
        count=total
        for axis,label in enumerate(runs):
            view=np.moveaxis(outside,axis,2)
            hit=np.zeros(int(label.max())+1,bool)
            hit[label[view]]=True
            view[...]=hit[label]
            outside&=~surface
    return outside

def to_segment(p,b):
    a=np.asarray(b.head,float);u=np.asarray(b.tail,float)-a
    s=np.clip((p-a)@u/max(u@u,1e-20),0,1)
    return np.linalg.norm(p-(a+s[:,None]*u),axis=1)

def inside_distances(ids,cells,centres,bones,origin,h,reach):
    """Shortest path from each bone to each solid voxel, in 26 directions."""
    n,m=len(cells),len(bones)
    d=np.full((n+1)*m,np.inf,np.float32)
    lost=[]
    for j,b in enumerate(bones):
        a=np.asarray(b.head,float);u=np.asarray(b.tail,float)-a
        p=a+np.linspace(0,1,int(np.linalg.norm(u)/h*4)+2)[:,None]*u
        c=np.floor((p-origin)/h).astype(np.intp)
        c=c[((c>=0)&(c<ids.shape)).all(axis=1)]
        seed=np.unique(ids[tuple(c.T)]);seed=seed[seed<n]
        if not len(seed):
            # A joint just outside the skin starts from the closest voxel.
            gap=to_segment(centres,b);k=int(gap.argmin())
            if gap[k]>3*h:lost.append(b.name);continue
            seed=np.array([k])
        d[seed*m+j]=to_segment(centres[seed],b)
    # Parallel relaxation. Only pairs that got closer in the last sweep spread again.
    near=[(ids[tuple((cells+s).T)],np.float32(h*np.sqrt(np.dot(s,s)))) for s in STEPS]
    active=np.flatnonzero(np.isfinite(d))
    changed=np.zeros(len(d),bool)
    while len(active):
        cell,bone=np.divmod(active,m)
        base=d[active]
        for target,step in near:
            # One direction never sends two sources to the same target.
            to=target[cell].astype(np.intp)*m+bone
            new=base+step
            better=(new<d[to])&(new<=reach)&(to<n*m)
            to=to[better]
            d[to]=new[better];changed[to]=True
        active=np.flatnonzero(changed)
        changed[active]=False
    return d.reshape(n+1,m),lost

def voxel_weights(v,t,bones,resolution=RESOLUTION,power=POWER):
    """Raw weights per vertex and bone, plus a report.

    Bones need name, head and tail. A vertex that no bone reaches gets a row of
    zeros; sanitize() replaces it with the fallback weights.
    """
    v=np.asarray(v,float);t=np.asarray(t,np.intp)
    if not len(t) or not np.isfinite(v).all():raise VoxelError("Voxel weights need a finite triangle mesh")
    pv,pt,holes=cap_holes(v,t)
    low,high=v.min(axis=0),v.max(axis=0)
    size=float((high-low).max())
    if size<=0:raise VoxelError("Voxel weights need a mesh with a size")
    h=size/resolution
    origin=low-2*h
    shape=tuple((np.ceil((high-low)/h).astype(int)+5).tolist())
    surface=surface_cells(pv,pt,origin,h,shape)
    solid=~fill_outside(surface)
    interior=int(np.count_nonzero(solid&~surface))
    if interior<.02*np.count_nonzero(surface):raise VoxelError("The mesh has no closed interior")
    n=int(np.count_nonzero(solid));m=len(bones)
    if n>MAX_CELLS and resolution>8:
        del surface,solid
        return voxel_weights(v,t,bones,max(8,int(.97*resolution*(MAX_CELLS/n)**(1/3))),power)
    cells=np.argwhere(solid)
    ids=np.full(shape,n,np.int32);ids[solid]=np.arange(n)
    centres=origin+(cells+.5)*h
    d,lost=inside_distances(ids,cells,centres,bones,origin,h,REACH*size)
    if len(lost)>.25*m:raise VoxelError(f"{len(lost)} of {m} bones are outside the body")
    home=ids[tuple(((v-origin)/h).astype(np.intp).T)]
    w=np.zeros((len(v),m),np.float32)
    # Paths through voxel centres are up to 13% too long and jump at voxel edges.
    # So start from the exact straight distance and add only the real detour.
    for j,b in enumerate(bones):
        straight=to_segment(v,b)
        path=d[home,j]
        far=straight+np.maximum(path-1.13*straight-2*h,0)
        w[:,j]=np.maximum(far/h,.5)**-power
    total=w.sum(axis=1,keepdims=True)
    np.divide(w,total,out=w,where=total>0)
    return w,{"resolution":resolution,"voxel_size":h,"grid":list(shape),"surface_voxels":int(np.count_nonzero(surface)),
              "interior_voxels":interior,"holes_capped":holes,"bones_without_voxels":lost,
              "unreached_vertices":int(np.count_nonzero(total<=0))}
