"""Limited, baseline-relative BVH overlap audit of disjoint anatomical regions."""
from itertools import combinations
import numpy as np
from mathutils.bvhtree import BVHTree

def make_regions(triangles,primary,bones):
    labels=np.array([b.region for b in bones])[primary]
    uniform=np.all(labels[triangles]==labels[triangles[:,0,None]],axis=1)
    regions={}
    for name in np.unique(labels):
        if name=="trunk":continue
        ix=np.flatnonzero(uniform&(labels[triangles[:,0]]==name))
        if len(ix)>5:regions[str(name)]=triangles[ix]
    return regions

def pair_allowed(a,b):
    # Only non-neighboring regions. Trunk interfaces are deliberately
    # excluded, as are same-side hand/arm joints.
    if a.startswith("digit.") and b.startswith("digit."):return a!=b
    if a.startswith("digit.") and b.startswith("arm."):return a.split(".")[1]!=b.split(".")[1]
    if b.startswith("digit.") and a.startswith("arm."):return b.split(".")[1]!=a.split(".")[1]
    return a!=b

def overlaps(vertices,regions):
    verts=vertices.tolist()
    trees={}; bounds={};out={}
    for a,t in regions.items():
        pts=vertices[np.unique(t)]
        bounds[a]=(pts.min(0),pts.max(0))
    for a,b in combinations(sorted(regions),2):
        if not pair_allowed(a,b):continue
        key=a+" | "+b
        alo,ahi=bounds[a];blo,bhi=bounds[b]
        if np.any(ahi<blo) or np.any(bhi<alo):continue
        for name in (a,b):
            if name not in trees:
                trees[name]=BVHTree.FromPolygons(verts,regions[name].tolist(),all_triangles=True,epsilon=0.0)
        hits=trees[a].overlap(trees[b])
        # Exclude topology-adjacent triangles (same vertex indices).
        n=sum(not np.isin(regions[a][i],regions[b][j]).any() for i,j in hits)
        if n:out[key]=int(n)
    return out

def audit(rig,body,v,t,primary,bones,front,pose_set,poses,evaluated,mode):
    if mode=="off":return {"mode":"off","status":"SKIPPED","passed":True}
    regs=make_regions(t,primary,bones)
    pose_set(rig,[])
    baseline=overlaps(evaluated(body),regs)
    records=[];flagged=0
    try:
        for name,changes in poses(front,rig):
            pose_set(rig,changes)
            hit=overlaps(evaluated(body),regs)
            new={k:n-baseline.get(k,0) for k,n in hit.items() if n>baseline.get(k,0)}
            flags={k:n for k,n in new.items() if n>=max(12,round(.003*min(len(regs[x]) for x in k.split(" | "))))}
            flagged+=len(flags)
            records.append({"pose":name,"pairs":hit,"new_overlap_pairs":new,"flagged":flags})
    finally:pose_set(rig,[])
    return {"mode":mode,"status":"FLAGGED" if flagged else "CLEAR","regions":{k:len(v) for k,v in regs.items()},
            "baseline":baseline,"flagged_pairs":flagged,"poses":records,
            "passed":bool(mode!="strict" or not flagged),
            "scope":"BVH triangle overlap counts for separated dominant regions of body only; not full self-intersection or garment checking"}
