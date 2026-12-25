"""Objects that must not bend or must stay out of the rig. NumPy and standard library only."""
import re
import numpy as np

RIGID_WORDS=set("""hat cap helmet helm crown mask glasses goggles hair ponytail horn horns earring earrings sword blade
knife dagger axe hammer mace spear staff shield gun rifle pistol bow quiver weapon armor armour plate pauldron
pauldrons shoulderpad backpack watch buckle prop""".split())
IGNORE_WORDS={"floor","ground","plane","backdrop","background","pedestal","turntable","grid"}

class PartError(ValueError):
    """A wrong option. Not a FitError, so other joint placements are not tried."""

def matches(pattern,names):
    """Names matching a case-insensitive pattern where only * is special."""
    if pattern in names:return [pattern]
    test=re.compile(".*".join(map(re.escape,pattern.split("*"))),re.IGNORECASE|re.DOTALL)
    return [n for n in names if test.fullmatch(n)]

def find_objects(pattern,names):
    found=matches(pattern,names)
    if not found:raise PartError(f'No object matches "{pattern}". Objects in this file: '+", ".join(names))
    if len(found)>1 and "*" not in pattern:
        raise PartError(f'"{pattern}" matches several objects that differ only in case: '+", ".join(found))
    return found

def find_bone(pattern,bones):
    found=matches(pattern,bones)
    if not found:raise PartError(f'No bone matches "{pattern}". Bones in this skeleton: '+", ".join(bones))
    if len(found)>1:raise PartError(f'"{pattern}" matches several bones: '+", ".join(found))
    return found[0]

def resolve(names,rigid,ignore):
    """Return {object: requested bone or None} and the ignored objects, both in file order."""
    wanted={}
    for spec in rigid:
        pattern,bone=spec,None
        # An object name may itself contain "=".
        if "=" in spec and not matches(spec,names):
            pattern,bone=(s.strip() for s in spec.rsplit("=",1))
        for n in find_objects(pattern,names):
            wanted.setdefault(n,{}).setdefault("*" in pattern,set()).add(bone or None)
    treat={}
    for n in names:
        if n not in wanted:continue
        # A plain name is more specific than a wildcard.
        choices=wanted[n][min(wanted[n])]
        if len(choices)>1:choices=choices-{None}
        if len({b.lower() for b in choices if b})>1:
            raise PartError(f'"{n}" is assigned to two bones: '+", ".join(sorted(choices)))
        treat[n]=min(choices,key=str)
    skipped={n for pattern in ignore for n in find_objects(pattern,names)}
    both=[n for n in names if n in skipped and n in treat]
    if both:raise PartError("Objects cannot be both rigid and ignored: "+", ".join(both))
    if len(skipped)+len(treat)==len(names):raise PartError("No object is left to use as the body")
    return treat,[n for n in names if n in skipped]

def nearest(points,body):
    """Closest body vertex and its distance for every point."""
    centre=body.mean(axis=0)
    p,b=points-centre,body-centre
    bb=(b*b).sum(axis=1)
    index=np.empty(len(p),np.int64)
    for start in range(0,len(p),128):
        q=p[start:start+128]
        index[start:start+128]=(bb-2*q@b.T).argmin(axis=1)
    return index,np.linalg.norm(p-b[index],axis=1)

def _sample(count,limit):
    return np.unique(np.linspace(0,count-1,min(count,limit)).astype(int))

def nearest_bone(points,body_v,body_w,bones,height):
    """Bone with most weight where the object is closest to the body, and that gap.

    Finger weights count for the hand, so a curled finger does not swing a held object.
    An object touching the same bone on both sides uses their first central parent.
    """
    rows=_sample(len(body_v),20000)
    index,gap=nearest(points[_sample(len(points),4000)],body_v[rows])
    total=np.asarray(body_w[rows[index[gap<=gap.min()+.02*height]]],float).sum(axis=0)
    order={b.name:i for i,b in enumerate(bones)}
    for i,b in enumerate(bones):
        j=i
        while bones[j].region.startswith("digit.") and bones[j].parent in order:j=order[bones[j].parent]
        if j!=i:total[j]+=total[i];total[i]=0
    best=bones[int(total.argmax())]
    # A belt over both thighs belongs to the pelvis, not to one leg.
    other=best.name[:-1]+{"L":"R","R":"L"}.get(best.name[-1],"") if best.name[-2:] in (".L",".R") else None
    if other in order and total[order[other]]>=.3*total[order[best.name]]:
        while best.parent in order and best.name[-2:] in (".L",".R"):best=bones[order[best.parent]]
    return best.name,float(gap.min())

def rigid_weights(count,bone,width):
    w=np.zeros((count,width),np.float32)
    w[:,bone]=1
    return w

def deviation(rest,posed,matrix):
    """Largest distance between posed vertices and the rest shape moved by one matrix."""
    return float(np.linalg.norm(rest@matrix[:3,:3].T+matrix[:3,3]-posed,axis=1).max())

def far_fraction(points,body,size):
    _,gap=nearest(points[_sample(len(points),4000)],body[_sample(len(body),20000)])
    return float(np.mean(gap>.15*size))

def suggest(name,is_body,far):
    if is_body:return "body"
    words={w.lower() for w in re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])",name)}
    if words&IGNORE_WORDS:return f'--ignore "{name}"'
    if words&RIGID_WORDS:return f'--rigid "{name}"'
    if far>.02:return f'far from the body: --rigid "{name}" or --ignore "{name}"'
    return "clothing with smooth weights (no option)"
