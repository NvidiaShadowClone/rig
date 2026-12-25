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

def overlaps(vertices,regions,contacts=None):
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
        hits=[(i,j) for i,j in hits if not np.isin(regions[a][i],regions[b][j]).any()]
        if hits:out[key]=len(hits)
        if hits and contacts is not None:contacts[key]=np.array(hits)
    return out

def near_contact(centers,touched,radius):
    """Triangles of one region within radius of those that touch at rest."""
    seeds=centers[np.unique(touched)];seeds=seeds[::len(seeds)//1000+1]
    near=np.zeros(len(centers),bool)
    for i in range(0,len(centers),2048):
        near[i:i+2048]=(((centers[i:i+2048,None]-seeds)**2).sum(2)<=radius**2).any(1)
    return near

def audit(rig,body,v,t,primary,bones,front,pose_set,poses,evaluated,mode):
    if mode=="off":return {"mode":"off","status":"SKIPPED","passed":True}
    regs=make_regions(t,primary,bones)
    pose_set(rig,[])
    rest=evaluated(body);touching={}
    baseline=overlaps(rest,regs,touching)
    # A pair that touches at rest hides equally large contacts elsewhere, so
    # hits away from the rest contact on both sides are reported for review.
    radius=.03*float(np.ptp(rest,axis=0).max())
    around={k:[near_contact(rest[regs[x]].mean(1),hits[:,i],radius) for i,x in enumerate(k.split(" | "))] for k,hits in touching.items()}
    records=[];flagged=0;moved=0
    try:
        for name,changes in poses(front,rig):
            pose_set(rig,changes)
            found={};hit=overlaps(evaluated(body),regs,found)
            new={k:n-baseline.get(k,0) for k,n in hit.items() if n>baseline.get(k,0)}
            limit={k:max(12,round(.003*min(len(regs[x]) for x in k.split(" | ")))) for k in hit}
            flags={k:n for k,n in new.items() if n>=limit[k]}
            flagged+=len(flags)
            away={k:int((~around[k][0][found[k][:,0]]&~around[k][1][found[k][:,1]]).sum()) for k in hit if k in around and k not in flags}
            away={k:n for k,n in away.items() if n>=limit[k]};moved+=len(away)
            records.append({"pose":name,"pairs":hit,"new_overlap_pairs":new,"flagged":flags,"moved_contacts":away})
    finally:pose_set(rig,[])
    return {"mode":mode,"status":"FLAGGED" if flagged else "REVIEW" if moved else "CLEAR","regions":{k:len(v) for k,v in regs.items()},
            "baseline":baseline,"flagged_pairs":flagged,"poses":records,
            "passed":bool(mode!="strict" or not flagged),
            "scope":"BVH triangle overlap counts for separated dominant regions of body only; not full self-intersection or garment checking"}
