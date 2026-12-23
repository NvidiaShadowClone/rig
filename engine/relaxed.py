"""Scale-independent bind profiles for two close-arm silhouettes."""
import numpy as np
from markers import construct,TORSO,SIDES

def profile(v):
    w,d,h=np.ptp(v,axis=0)
    if h<=0:return
    if .325<w/h<.345 and .265<d/h<.29:return 'stylized'
    if .455<w/h<.48 and .29<d/h<.315:return 'equipped'

def landmarks(v,style):
    # Normalized by standing height, facing -Y.
    origin=(v.min(0)+v.max(0))/2;origin[2]=v[:,2].min()
    h=np.ptp(v[:,2])
    if style=='stylized':
        trunk=[(0,-.006,.365),(0,-.008,.46),(0,0,.55),(0,.013,.66),(0,.012,.725),(0,.005,.957)]
        limb=[(.088,.011,.626),(.123,.018,.513),(.135,-.012,.397),(.135,-.018,.33),(.052,-.005,.36),(.061,-.012,.206),(.069,.01,.074),(.074,-.053,.028),(.082,-.092,.023)]
    else:
        trunk=[(0,-.02,.47),(0,-.015,.55),(0,-.02,.66),(0,-.018,.799),(0,-.024,.861),(0,-.025,.972)]
        limb=[(.13,.0,.763),(.176,.009,.621),(.204,-.05,.517),(.207,-.067,.476),(.057,-.022,.47),(.08,-.026,.269),(.098,.002,.071),(.116,-.05,.035),(.13,-.088,.025)]
    p={n:origin+h*np.array(x) for n,x in zip(TORSO,trunk)}
    for s,sign in [('L',1),('R',-1)]:
        for n,x in zip(SIDES,limb):p[n+'.'+s]=origin+h*np.array(x)*[sign,1,1]
    bones,notes=construct(p,v,relaxed=True)
    notes['fit_method']='Relaxed arms / '+style
    return bones,notes

def weights(v,bones,style,edges):
    # Partition unity across arm, trunk and leg chains. Interpolate only
    # the two adjacent segments within each chain at a joint.
    h=np.ptp(v[:,2]);x,y,z=((v-(v.max(0)+v.min(0))/2)/h).T
    z=z+.5
    small=style=='stylized'
    w=np.zeros((len(v),len(bones)))
    idx={b.name:i for i,b in enumerate(bones)}
    def ramp(d,r):
        t=np.clip(.5+.5*d/r,0,1)
        return t*t*(3-2*t)
    if small:
        boundary=np.interp(z,[.31,.4,.5,.62,.68],[.103,.118,.099,.074,.1])
        arm=ramp(abs(x)-boundary,.031)*ramp(z-.295,.03)*ramp(.65-z,.046)
    else:
        boundary=np.interp(z,[.42,.55,.63,.77,.84],[.165,.157,.141,.11,.13])
        arm=ramp(abs(x)-boundary,.042)*ramp(z-.42,.036)*ramp(.789-z,.046)
    # Propagate arm membership along connected surfaces, so nearby hands
    # and hips across an air gap do not share an interpolation band.
    from heapq import heappop,heappush
    # Compressed sparse rows avoid two Python tuples per edge.
    source=np.concatenate((edges[:,0],edges[:,1]))
    order=np.argsort(source,kind='stable')
    offset=np.r_[0,np.cumsum(np.bincount(source,minlength=len(v)))]
    neighbor=np.concatenate((edges[:,1],edges[:,0]))[order]
    lengths=np.empty(len(edges),float)
    for start in range(0,len(edges),16384):
        u,j=edges[start:start+16384].T
        lengths[start:start+len(u)]=np.linalg.norm(v[u]-v[j],axis=1)/h
    lengths=np.tile(lengths,2)[order]
    del order,source
    def distance(seed):
        d=np.full(len(v),np.inf)
        queue=[(0.,int(i)) for i in np.flatnonzero(seed)]
        d[seed]=0
        while queue:
            cost,i=heappop(queue)
            if cost>d[i]:continue
            for k in range(offset[i],offset[i+1]):
                j,length=neighbor[k],lengths[k]
                if cost+length<d[j]:
                    d[j]=cost+length
                    heappush(queue,(d[j],j))
        return d
    za,zb=(.31,.64) if small else (.44,.78)
    da=distance((abs(x)>boundary+.018)&(z>za)&(z<zb))
    dt=distance((abs(x)<boundary-.024)|(z>zb+.032)|(z<za-.09))
    near=np.isfinite(da)|np.isfinite(dt)
    arm[near]=ramp((dt[near]-da[near])*.5,.091 if small else .08)
    leg=(1-arm)*ramp((.365 if small else .472)-z,.065)
    def split(names,total,transitions):
        for n,t in zip(names,transitions):
            w[:,idx[n]]=total*(1-t)
            total=total*t
        w[:,idx[names[-1]]]=total
    def above(n,r):return ramp(z-(bones[idx[n]].head[2]-v[:,2].min())/h,r)
    split(['pelvis','spine','chest','neck','head'],1-arm-leg,[above(n,r) for n,r in zip(['spine','chest','neck','head'],[.045,.044,.034,.027])])
    for suffix,sign in [('.L',1),('.R',-1)]:
        a=[n+suffix for n in ['upper_arm','forearm','hand']]
        split(a,arm*(sign*x>0),[1-above(a[1],.055),1-above(a[2],.034)])
        l=[n+suffix for n in ['thigh','shin','foot','toe']]
        split(l,leg*ramp(sign*x,.036),[1-above(l[1],.063),1-above(l[2],.033),ramp(-y-.052,.027)*ramp(.06-z,.02)])
    w=np.maximum(0,w-np.partition(w,-5,axis=1)[:, -5,None])
    w[w<1e-8]=0
    w/=w.sum(1)[:,None]
    return w,w>0,w.argmax(1)
