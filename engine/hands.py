"""Cross-section tracking for visible, separated fingers; no inferred phantom digits."""
import numpy as np
from fit import Bone, FitError

DIGITS=("thumb","index","middle","ring","pinky")

def section_loops(v,t,x,step,height):
    """Connected intersection contours in a plane. Weld only contour endpoints."""
    tv=v[t]
    active=tv[(tv[:,:,0].min(1)<x)&(tv[:,:,0].max(1)>x)]
    if not len(active): return []
    points=[]
    for a,b in ((0,1),(1,2),(2,0)):
        p,q=active[:,a],active[:,b]
        keep=(p[:,0]<x)!=(q[:,0]<x)
        frac=np.divide(x-p[:,0],q[:,0]-p[:,0],out=np.zeros(len(p)),where=keep)
        pts=p[:,1:]+frac[:,None]*(q[:,1:]-p[:,1:])
        points.append((keep,pts))
    # Exactly two intersections per nondegenerate face.
    sums=sum(k.astype(int) for k,_ in points)
    if not np.any(sums==2): return []
    seg=np.zeros((len(active),2,2)); slot=np.zeros(len(active),int)
    for k,p in points:
        ix=np.flatnonzero(k&(sums==2))
        seg[ix,slot[ix]]=p[ix];slot[ix]+=1
    seg=seg[sums==2]
    tol=max(height*2e-6,1e-10)
    keys=np.rint(seg.reshape(-1,2)/tol).astype(np.int64)
    _,ids=np.unique(keys,axis=0,return_inverse=True)
    parent=np.arange(ids.max()+1)
    def root(a):
        while parent[a]!=a:
            parent[a]=parent[parent[a]];a=parent[a]
        return a
    for a,b in ids.reshape(-1,2):
        a,b=root(a),root(b)
        if a!=b: parent[b]=a
    groups={}
    for i,a in enumerate(ids[::2]):
        groups.setdefault(root(a),[]).append(i)
    loops=[]
    for ix in groups.values():
        ss=seg[ix]; d=np.linalg.norm(ss[:,1]-ss[:,0],axis=1)
        length=d.sum()
        if len(ix)<5 or length<height*.012: continue
        center=np.average(ss.mean(1),weights=d,axis=0)
        radius=np.percentile(np.linalg.norm(ss.reshape(-1,2)-center,axis=1),90)
        # A closed contour should have almost all endpoints paired.
        degrees=np.bincount(ids.reshape(-1,2)[ix].ravel())
        nonzero=degrees[degrees>0]
        closed=float(np.mean(nonzero==2))
        if radius>=height*.002 and closed>=.75:
            loops.append((center,float(radius),float(length)))
    return loops

def fit_side(vertices,triangles,bones,side,H,front):
    table={b.name:b for b in bones}
    hand=table["hand."+side]; fore=table["forearm."+side]
    # Estimate longitudinal direction from forearm, not fingertips.
    u=fore.tail-fore.head;u=u/np.linalg.norm(u)
    ref=np.array([0.,float(front),0.])
    a=ref-u*np.dot(ref,u)
    if np.linalg.norm(a)<.2: a=np.array([0.,0.,1.])-u*u[2]
    a/=np.linalg.norm(a); b=np.cross(u,a)
    frame=np.stack([u,a,b],axis=1)
    origin=fore.head.copy()
    vv=(vertices-origin)@frame
    sign=1 if side=="L" else -1
    pelvis=table["pelvis"].head
    # Exclude body/other arm. Restrict triangles to distal side.
    chosen=(sign*(vertices[:,0]-pelvis[0])>.30*H)
    tri=triangles[np.all(chosen[triangles],axis=1)]
    if not len(tri): return None,{"side":side,"reason":"no distal hand surface","tracks":0,"max_simultaneous_contours":0}
    distal=float(np.percentile(vv[np.unique(tri),0],99.9))
    step=H*.00165
    start=max(float((hand.head-origin)@u)-.055*H,distal-.145*H)
    samples=np.arange(start,distal-.001*H,step)+step*.23
    # Collect and track compact closed contours only. Palm contours are larger.
    tracks=[]; max_active=0
    for z in samples:
        loops=section_loops(vv,tri,z,step,H)
        small=[(c,r,l) for c,r,l in loops if r<=.016*H and l<=.11*H]
        max_active=max(max_active,len(small))
        # Associate adjacent centers, with no merging between separate digits.
        pairs=[]
        for i,tr in enumerate(tracks):
            prev=tr[-1]
            if z-prev[0]>step*2.2: continue
            for j,(c,r,l) in enumerate(small):
                dist=np.linalg.norm(c-prev[1])
                if dist<max(.006*H,2.3*step) and abs(r-prev[2])<.008*H:
                    pairs.append((dist+abs(r-prev[2])*.25,i,j))
        used_i=set();used_j=set()
        for _,i,j in sorted(pairs):
            if i in used_i or j in used_j:continue
            c,r,l=small[j];tracks[i].append((z,c,r));used_i.add(i);used_j.add(j)
        for j,(c,r,l) in enumerate(small):
            if j not in used_j:tracks.append([(z,c,r)])
    viable=[tr for tr in tracks if len(tr)>=7 and tr[-1][0]-tr[0][0]>=.012*H]
    diag={"side":side,"tracks":len(viable),"max_simultaneous_contours":max_active,
          "track_lengths":[round((x[-1][0]-x[0][0])/H,4) for x in viable]}
    if len(viable)!=5:
        diag["reason"]="five independent digit tracks not established"
        return None,diag
    # Thumb is the branch with the most proximal terminal x. Other four
    # branches must run distally from a roughly shared palm border.
    viable.sort(key=lambda t:t[-1][0])
    thumb=viable[0]; fingers=viable[1:]
    if fingers[0][-1][0]-thumb[-1][0]<.007*H:
        diag["reason"]="thumb could not be distinguished"; return None,diag
    # Order long digits by the spread axis of their roots. Thumb selects radial side.
    roots=np.array([tr[0][1] for tr in fingers])
    _,_,vt=np.linalg.svd(roots-roots.mean(0),full_matrices=False)
    spread=vt[0]; positions=roots@spread; th=thumb[-1][1]@spread
    if abs(th-positions.min())>abs(th-positions.max()):spread=-spread
    fingers=sorted(fingers,key=lambda tr:float(tr[0][1]@spread))
    if np.min(np.diff([float(tr[0][1]@spread) for tr in fingers]))<.007*H:
        diag["reason"]="digit bases not separable"; return None,diag
    first_knuckle=min(tr[0][0] for tr in fingers)-.006*H
    fingers=[thumb]+fingers
    diag["track_start_end"]=[[float(tr[0][0]),float(tr[-1][0])] for tr in fingers]
    def world(x,y): return origin+frame@np.array([x,y[0],y[1]])
    added=[]
    bases=[]
    for name,tr in zip(DIGITS,fingers):
        xx=np.asarray([p[0] for p in tr]); yz=np.asarray([p[1] for p in tr])
        span=xx[-1]-xx[0]
        # Move the base just proximal to the first distinct contour; retain
        # measured centerline samples for three segments.
        base=xx[0]-.012*H if name=="thumb" else min(xx[0]-.004*H,first_knuckle)
        base=max(base,xx[0]-.026*H)
        tip=xx[-1]-.0008*H
        full=tip-base
        ts=[base,base+.44*full,base+.74*full,tip]
        def interp(x):
            if x>=xx[0]:return np.array([np.interp(x,xx,yz[:,i]) for i in range(2)])
            k=min(6,len(xx))
            slope=(yz[k-1]-yz[0])/(xx[k-1]-xx[0])
            slope=np.clip(slope,-1.5,1.5)
            return yz[0]+(x-xx[0])*slope
        pts=[world(x,interp(x)) for x in ts]
        if any(np.linalg.norm(pts[i+1]-pts[i])<.0027*H for i in range(3)):
            diag["reason"]="digit segments too short";return None,diag
        bases.append(pts[0]); parent=hand.name
        for i in range(3):
            bn=f"{name}.{i+1:02d}.{side}"
            added.append(Bone(bn,pts[i],pts[i+1],parent,f"digit.{side}.{name}"))
            parent=bn
    root=np.mean(bases[1:],axis=0)
    # Locate wrist behind proximal knuckles; derive hand length from detected digit spans.
    palm_length=np.clip(np.median([np.linalg.norm(tr[0][1]-tr[-1][1])+tr[-1][0]-tr[0][0] for tr in fingers[1:]])*1.35,.043*H,.060*H)
    wrist=root-u*palm_length
    if np.linalg.norm(wrist-fore.head)<.055*H:
        diag["reason"]="wrist too close to elbow";return None,diag
    diag.update({"status":"ARTICULATED","digit_count":5,"wrist":wrist.tolist(),"knuckle_center":root.tolist()})
    return (added,wrist,root),diag

def extend_hands(vertices,triangles,bones,notes,mode="auto"):
    if mode=="body":
        notes["hands"]={"mode":"body","status":"BODY_ONLY","sides":[]}
        return bones
    H=notes["height"];front=1 if notes["front_axis"]=="+Y" else -1
    results=[fit_side(vertices,triangles,bones,side,H,front) for side in ("L","R")]
    diags=[diag for _,diag in results]
    if not all(r is not None for r,_ in results):
        notes["hands"]={"mode":mode,"status":"UNRESOLVED","sides":diags}
        if mode=="required" or any(d["tracks"]>=3 or d["max_simultaneous_contours"]>=3 for d in diags):
            raise FitError("Five separate digit tracks could not be fitted on both sides; required or detected hand detail is unresolved")
        notes["hands"]["status"]="BODY_ONLY"
        return bones
    lookup={b.name:b for b in bones}
    new=list(bones)
    for side,(result,diag) in zip(("L","R"),results):
        added,wrist,root=result
        lookup["forearm."+side].tail=wrist
        lookup["hand."+side].head=wrist
        lookup["hand."+side].tail=root
        new+=added
    notes["hands"]={"mode":mode,"status":"ARTICULATED","sides":diags}
    notes["hand_detail"]="five detected digits with three bones each, per side"
    notes["bone_count"]=len(new)
    return new
