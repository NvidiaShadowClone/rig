"""Bone names of common engines for the exported deform skeleton. Pure Python, no bpy.

Name sources: Godot SkeletonProfileHumanoid (MIT), the VRM 1.0 humanoid specification and
Unity's HumanBodyBones. Mixamo and Unreal names come from third-party skeleton listings.
"""
from contextlib import contextmanager
from dataclasses import replace

SCHEMES=("autorig","mixamo","unreal","unity","vrm","godot")

# native: mixamo, unreal, unity, godot
CENTER={
    "pelvis":("Hips","pelvis","Hips","Hips"),
    "spine":("Spine","spine_01","Spine","Spine"),
    "chest":("Spine1","spine_02","Chest","Chest"),
    "neck":("Neck","neck_01","Neck","Neck"),
    "head":("Head","head","Head","Head"),
}
# One side; Left/Right or _l/_r is added below. Mixamo "Arm" is the upper arm and "Leg" the
# shin. Unity counts thumb joints from Proximal, Godot and VRM 1.0 from Metacarpal.
SIDED={
    "clavicle":("Shoulder","clavicle","Shoulder","Shoulder"),
    "upper_arm":("Arm","upperarm","UpperArm","UpperArm"),
    "forearm":("ForeArm","lowerarm","LowerArm","LowerArm"),
    "hand":("Hand","hand","Hand","Hand"),
    "thigh":("UpLeg","thigh","UpperLeg","UpperLeg"),
    "shin":("Leg","calf","LowerLeg","LowerLeg"),
    "foot":("Foot","foot","Foot","Foot"),
    "toe":("ToeBase","ball","Toes","Toes"),
    "thumb.01":("HandThumb1","thumb_01","ThumbProximal","ThumbMetacarpal"),
    "thumb.02":("HandThumb2","thumb_02","ThumbIntermediate","ThumbProximal"),
    "thumb.03":("HandThumb3","thumb_03","ThumbDistal","ThumbDistal"),
    "index.01":("HandIndex1","index_01","IndexProximal","IndexProximal"),
    "index.02":("HandIndex2","index_02","IndexIntermediate","IndexIntermediate"),
    "index.03":("HandIndex3","index_03","IndexDistal","IndexDistal"),
    "middle.01":("HandMiddle1","middle_01","MiddleProximal","MiddleProximal"),
    "middle.02":("HandMiddle2","middle_02","MiddleIntermediate","MiddleIntermediate"),
    "middle.03":("HandMiddle3","middle_03","MiddleDistal","MiddleDistal"),
    "ring.01":("HandRing1","ring_01","RingProximal","RingProximal"),
    "ring.02":("HandRing2","ring_02","RingIntermediate","RingIntermediate"),
    "ring.03":("HandRing3","ring_03","RingDistal","RingDistal"),
    "pinky.01":("HandPinky1","pinky_01","LittleProximal","LittleProximal"),
    "pinky.02":("HandPinky2","pinky_02","LittleIntermediate","LittleIntermediate"),
    "pinky.03":("HandPinky3","pinky_03","LittleDistal","LittleDistal"),
}
COLUMN={"mixamo":0,"unreal":1,"unity":2,"godot":3,"vrm":3}

def names(scheme):
    """Native name to engine name for all 51 deform bones."""
    if scheme not in SCHEMES:raise ValueError("Unknown bone naming scheme: "+str(scheme))
    native=list(CENTER)+[part+"."+side for side in "LR" for part in SIDED]
    if scheme=="autorig":return {n:n for n in native}
    col=COLUMN[scheme]
    table={}
    for n in native:
        if n in CENTER:new=CENTER[n][col]
        else:
            part,side=n.rsplit(".",1)
            new=SIDED[part][col]
            new=new+"_"+side.lower() if scheme=="unreal" else {"L":"Left","R":"Right"}[side]+new
        if scheme=="mixamo":new="mixamorig:"+new
        # VRM 1.0 uses the Godot names with a lower-case first letter.
        if scheme=="vrm":new=new[0].lower()+new[1:]
        table[n]=new
    return table

def rename_bones(bones,table):
    """Copies of fit.Bone records with new names and parents. Unlisted names stay."""
    return [replace(b,name=table.get(b.name,b.name),parent=table.get(b.parent,b.parent)) for b in bones]

def _rename(rig,meshes,pairs):
    for old,new in pairs:
        if old==new:continue
        bone=rig.data.bones[old]
        bone.name=new
        got=bone.name
        # Blender may already have renamed the group together with the bone.
        for o in meshes:
            if old in o.vertex_groups:o.vertex_groups[old].name=got
        if got!=new:
            _rename(rig,meshes,[(got,old)])
            raise ValueError("Bone name already in use: "+new)

@contextmanager
def renamed(rig,meshes,table):
    """Give bones and vertex groups engine names inside the block, then restore them."""
    pairs=[(b.name,table[b.name]) for b in rig.data.bones if b.name in table]
    done=[]
    try:
        for pair in pairs:
            _rename(rig,meshes,[pair])
            done.append(pair)
        yield
    finally:_rename(rig,meshes,[(new,old) for old,new in reversed(done)])
