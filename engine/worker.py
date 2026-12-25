"""Run in Blender 4.x: --background --disable-autoexec --python worker.py -- ..."""
from pathlib import Path
import argparse, sys, json, traceback, time, shutil, math
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bpy
import numpy as np
from mathutils import Vector, Matrix
from mathutils.kdtree import KDTree
from fit import fit, sampled_surface, FitError
from hands import extend_hands, DIGITS
from collisions import audit
from markers import load as load_markers, from_bones as marker_points, construct as marker_bones, LANDMARKS, orientation_from_landmarks
from controls import build_controls, validate_controls, CONTROL_NAMES, align_chain_rolls
from weights import geometry_weights, sanitize, verify, normalize, smooth_series

import relaxed,adaptive,refine,parts
from surface import measures
from seams import weld, edge_peak
VERSION="0.7.0"
TESTED_BLENDER=(4,3)
def log(msg): print("AUTORIG | "+msg,flush=True)
def read_mesh(obj):
    mesh=obj.data
    a=np.empty(len(mesh.vertices)*3,dtype=np.float32); mesh.vertices.foreach_get("co",a)
    e=np.empty(len(mesh.edges)*2,dtype=np.int32); mesh.edges.foreach_get("vertices",e)
    mesh.calc_loop_triangles()
    t=np.empty(len(mesh.loop_triangles)*3,dtype=np.int32); mesh.loop_triangles.foreach_get("vertices",t)
    return a.reshape(-1,3).astype(float),e.reshape(-1,2),t.reshape(-1,3)

def import_model(path,choose=None):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    ext=path.suffix.lower()
    if ext in (".glb",".gltf"): bpy.ops.import_scene.gltf(filepath=str(path))
    elif ext==".fbx": bpy.ops.import_scene.fbx(filepath=str(path),use_anim=True,use_image_search=False)
    elif ext==".obj": bpy.ops.wm.obj_import(filepath=str(path))
    elif ext==".stl": bpy.ops.wm.stl_import(filepath=str(path))
    else: raise FitError("Supported inputs: OBJ, FBX, GLB, GLTF, STL")
    if any(o.type=="ARMATURE" for o in bpy.context.scene.objects):
        return None
    meshes=[o for o in bpy.context.scene.objects if o.type=="MESH" and len(o.data.vertices)]
    if not meshes: raise FitError("No valid meshes in input")
    if choose:meshes=choose(meshes)
    if sum(len(o.data.vertices) for o in meshes)>300000:
        raise FitError("Vertex limit for this release is 300,000 across input meshes")
    # Bake existing object transforms into new mesh data, not the original file.
    for o in meshes:
        if o.modifiers or o.data.shape_keys:
            raise FitError("Input contains modifiers or shape keys; use an unrigged baked mesh")
        mw=o.matrix_world.copy()
        if o.data.users>1:o.data=o.data.copy()
        o.data.transform(mw)
        o.parent=None; o.matrix_world=Matrix.Identity(4)
        o.animation_data_clear()
        o.data.update()
        for g in list(o.vertex_groups): o.vertex_groups.remove(g)
    for o in list(bpy.context.scene.objects):
        if o not in meshes: bpy.data.objects.remove(o,do_unlink=True)
    return meshes

def select_body(meshes):
    # Prioritize a complete body rather than short accessories.
    data={o:read_mesh(o) for o in meshes}
    max_h=max(np.ptp(d[0],axis=0).max() for d in data.values())
    candidates=[o for o in meshes if np.ptp(data[o][0],axis=0).max()>=.85*max_h and len(data[o][0])>=100]
    if not candidates: raise FitError("No complete body mesh detected")
    if len(candidates)==1:return candidates[0],data
    def score(o):
        v,e,t=data[o]
        area=measures(v,t).sum()
        named=any(x in o.name.lower() for x in ("body","human","character","skin"))
        return (named,area)
    return max(candidates,key=score),data

def check_bones_inside(v,t,bones,height):
    # Ray parity against the actual triangulated surface; reject many
    # external segments instead of relying only on body proportions.
    from mathutils.bvhtree import BVHTree
    tree=BVHTree.FromPolygons(v.tolist(),t.tolist(),all_triangles=True)
    directions=[Vector(x).normalized() for x in ((.73,.41,.52),(-.23,.89,.39),(.31,-.43,.84))]
    eps=height*1e-5
    def inside(point):
        votes=0
        for direction in directions:
            origin=Vector(point); hits=0
            for _ in range(80):
                loc,_,_,_=tree.ray_cast(origin,direction,height*3)
                if loc is None:break
                hits+=1; origin=loc+direction*eps
            votes+=hits%2
        return votes>=2
    results={}
    for b in bones:
        counts=sum(inside((1-f)*b.head+f*b.tail) for f in (.1,.3,.5,.7,.9))
        results[b.name]=int(counts)
    fraction=sum(results.values())/(5*len(bones))
    return {"inside_fraction":fraction,"samples_inside_per_bone":results,
            "samples_per_bone":5,"passed":bool(fraction>=.90 and min(results.values())>=3)}

def orient_and_fit(body,data,report,orientation,hands,markers=None,marker_matrix=None):
    import itertools
    v,e,t=data[body]
    cloud=sampled_surface(v,t)
    markers=markers or {}
    full=set(markers)==set(LANDMARKS)
    if full:
        matrices=[np.eye(3) if orientation=="preserve" else (marker_matrix if marker_matrix is not None else orientation_from_landmarks(markers))]
    else:matrices=[np.eye(3)]
    if orientation=="auto" and not full:
        for perm in itertools.permutations(range(3)):
            for signs in itertools.product((1.,-1.),repeat=3):
                m=np.eye(3)[list(perm)]*np.array(signs)[:,None]
                if np.linalg.det(m)>.5 and not np.array_equal(m,np.eye(3)):matrices.append(m)
        matrices[1:]=sorted(matrices[1:],key=lambda m:-np.trace(m))
    if not markers and orientation=="auto":
        matrices.extend(list(adaptive.frames(v))[1:])
    attempts=[]; report["orientation_attempts"]=attempts
    for m in matrices:
        vv=v@m.T
        try:
            if full:
                current={k:m@q for k,q in markers.items()};bones,notes=marker_bones(current,vv)
            else:
                bones,notes=fit(vv,cloud@m.T)
                if markers:
                    current=marker_points(bones);current.update({k:m@q for k,q in markers.items()})
                    bones,notes=marker_bones(current,vv)
            if orientation=="auto" and notes["front_axis"]=="+Y":
                if full:raise FitError("Marker left/right or forward orientation is inconsistent; preserve or correct markers")
                m=np.diag([-1.,-1.,1.])@m
                vv=v@m.T
                bones,notes=fit(vv,cloud@m.T)
                if markers:
                    current=marker_points(bones);current.update({k:m@q for k,q in markers.items()});bones,notes=marker_bones(current,vv)
            base_check=check_bones_inside(vv,t,bones,notes["height"])
            if not base_check["passed"]:raise FitError("Base bone containment failed")
        except FitError as ex:
            attempts.append({"matrix":m.tolist(),"status":"FAIL","reason":str(ex)})
            continue
        # Once body orientation is established, a hand failure must not be
        # disguised by trying a different body orientation.
        placed=marker_points(bones) if markers else {}
        try: bones=extend_hands(vv,t,bones,notes,hands)
        except FitError:
            report["fit"]=notes
            raise
        if markers:
            lookup={b.name:b for b in bones}
            for side in ("L","R"):
                if "wrist."+side in markers:
                    lookup["forearm."+side].tail=placed["wrist."+side].copy()
                    lookup["hand."+side].head=placed["wrist."+side].copy()
                if "palm."+side in markers:lookup["hand."+side].tail=placed["palm."+side].copy()
            notes["manual_landmarks"]=sorted(markers)
        containment=check_bones_inside(vv,t,bones,notes["height"])
        if not containment["passed"]:
            report["fit"]=notes;report["skeleton_containment"]=containment
            raise FitError("Fitted skeleton has external bone segments")
        attempts.append({"matrix":m.tolist(),"status":"PASS"})
        report["orientation"]={"mode":orientation,"rotated":not np.array_equal(m,np.eye(3)),"rotation_matrix":m.tolist()}
        if not np.array_equal(m,np.eye(3)):
            log("Normalizing input axis orientation")
            mat=Matrix(m.tolist()).to_4x4()
            for o,(ov,oe,ot) in list(data.items()):
                o.data.transform(mat);o.data.update()
                data[o]=(ov@m.T,oe,ot)
        return bones,notes,containment
    raise FitError("No supported upright humanoid orientation passed: "+attempts[0]["reason"])

def create_rig(bones):
    arm=bpy.data.armatures.new("VaultLabz Skeleton")
    rig=bpy.data.objects.new("VaultLabz Humanoid",arm)
    bpy.context.collection.objects.link(rig)
    bpy.ops.object.select_all(action="DESELECT")
    rig.select_set(True); bpy.context.view_layer.objects.active=rig
    bpy.ops.object.mode_set(mode="EDIT")
    for b in bones:
        eb=arm.edit_bones.new(b.name); eb.head=b.head; eb.tail=b.tail
        if b.parent:
            eb.parent=arm.edit_bones[b.parent]
            eb.use_connect=(eb.head-eb.parent.tail).length<1e-6
        # Consistent roll, avoid collinear align axis.
        axis=Vector((0,1,0))
        if abs(eb.y_axis.normalized().dot(axis))>.95: axis=Vector((1,0,0))
        eb.align_roll(axis)
    bpy.ops.object.mode_set(mode="OBJECT"); rig.show_in_front=True
    return rig

def bind(o,rig,bones,w):
    for g in list(o.vertex_groups): o.vertex_groups.remove(g)
    for m in list(o.modifiers):
        if m.type=="ARMATURE": o.modifiers.remove(m)
    o.parent=rig
    for j,b in enumerate(bones):
        group=o.vertex_groups.new(name=b.name)
        for i in np.flatnonzero(w[:,j]>0):
            group.add([int(i)],float(w[i,j]),"REPLACE")
    m=o.modifiers.new("VaultLabz Skin","ARMATURE")
    m.object=rig; m.use_deform_preserve_volume=False

def heat(o,rig,bones,v,t,joined):
    """Blender heat weights, one row per joined vertex."""
    if not joined.split:return heat_weights(o,rig,bones)
    mesh=bpy.data.meshes.new("AutoRig joined surface")
    mesh.from_pydata(joined.vertices(v).tolist(),[],joined.inverse[t].tolist())
    mesh.validate()
    copy=bpy.data.objects.new(mesh.name,mesh)
    bpy.context.collection.objects.link(copy)
    try:return heat_weights(copy,rig,bones)
    finally:
        bpy.data.objects.remove(copy,do_unlink=True)
        bpy.data.meshes.remove(mesh)

def heat_weights(o,rig,bones):
    bpy.ops.object.select_all(action="DESELECT")
    o.select_set(True); rig.select_set(True); bpy.context.view_layer.objects.active=rig
    for g in list(o.vertex_groups): o.vertex_groups.remove(g)
    for m in list(o.modifiers):
        if m.type=="ARMATURE": o.modifiers.remove(m)
    o.parent=None
    bpy.ops.object.parent_set(type="ARMATURE_AUTO")
    w=np.zeros((len(o.data.vertices),len(bones)),np.float32)
    lut={g.index:next((i for i,b in enumerate(bones) if b.name==g.name),-1) for g in o.vertex_groups}
    for v in o.data.vertices:
        for g in v.groups:
            j=lut.get(g.group,-1)
            if j>=0: w[v.index,j]=g.weight
    if np.count_nonzero(w.sum(axis=1)>0)<.95*len(w):
        raise RuntimeError("Heat binding did not cover 95% of vertices")
    return w

def pose_set(rig, changes):
    for p in rig.pose.bones: p.matrix_basis=Matrix.Identity(4); p.rotation_mode="QUATERNION"
    from mathutils import Quaternion
    for name,axis,degree in changes:
        p=rig.pose.bones[name]
        local=p.bone.matrix_local.to_3x3().inverted()@Vector(axis)
        p.rotation_quaternion=Quaternion(local.normalized(),math.radians(degree))
    bpy.context.view_layer.update()

def poses(front, rig):
    # All rotations specified against rest-bone world axes.
    X=(1,0,0); Y=(0,1,0); Z=(0,0,1)
    delta=[]
    for side in ("L","R"):
        b=rig.data.bones["upper_arm."+side]
        vec=b.tail_local-b.head_local
        rest=math.degrees(math.atan2(-vec.z,abs(vec.x)))
        delta.append(max(10,min(60,65-rest)))
    body_poses=[
        ("elbow_L_90",[("forearm.L",Z,front*90)]),
        ("elbow_R_90",[("forearm.R",Z,-front*90)]),
        ("shoulders_down",[("upper_arm.L",Y,delta[0]),("upper_arm.R",Y,-delta[1])]),
        ("shoulders_up",[("upper_arm.L",Y,-45),("upper_arm.R",Y,45)]),
        ("knee_L_90",[("shin.L",X,-front*90)]),
        ("knee_R_90",[("shin.R",X,-front*90)]),
        ("hip_flex",[("thigh.L",X,front*65),("thigh.R",X,front*45)]),
        ("squat",[("thigh.L",X,front*50),("thigh.R",X,front*50),("shin.L",X,-front*85),("shin.R",X,-front*85)]),
        ("torso_twist",[("chest",Z,35),("spine",Z,20)]),
        ("torso_bend",[("spine",X,25),("chest",X,15)]),
        ("head_turn",[("head",Z,55),("neck",X,15)]),
        ("wrist_flex",[("hand.L",Y,45),("hand.R",Y,-45)]),
        ("ankle_flex",[("foot.L",X,35),("foot.R",X,35)]),
        ("combined",[("upper_arm.L",Y,min(45,delta[0])),("forearm.L",Z,front*85),("upper_arm.R",Y,-min(40,delta[1])),("thigh.R",X,front*50),("shin.R",X,-front*65)]),
    ]
    if rig.get("relaxed_arms"):
        # With a vertical arm the forward bend is about lateral X.
        # Adduction from a lowered bind pose would push the hands into the thighs.
        body_poses[0:4]=[
            ("elbow_L_90",[("forearm.L",X,front*90)]),
            ("elbow_R_90",[("forearm.R",X,front*90)]),
            ("shoulders_forward",[("upper_arm.L",X,front*35),("upper_arm.R",X,front*35)]),
            ("shoulders_up",[("upper_arm.L",Y,-45),("upper_arm.R",Y,45)])]
        # Give hands clearance from hips during large trunk movements.
        for i in (8,9):
            body_poses[i][1].extend([("upper_arm.L",Y,-18),("upper_arm.R",Y,18)])
        body_poses[-3]=("wrist_flex",[("hand.L",X,front*45),("hand.R",X,front*45)])
        body_poses[-1]=("combined",[("upper_arm.L",Y,-35),("forearm.L",X,front*85),("upper_arm.R",Y,35),("thigh.R",X,front*50),("shin.R",X,-front*65)])
    if "index.01.L" in rig.data.bones:
        for side in ("L","R"):
            roots=[rig.data.bones[f"{name}.01.{side}"].head_local for name in DIGITS[1:]]
            breadth=(roots[-1]-roots[0]).normalized()
            length=(rig.data.bones["hand."+side].tail_local-rig.data.bones["hand."+side].head_local).normalized()
            normal=length.cross(breadth).normalized()
            if normal.z>0:normal=-normal
            curls=[]; extension=[]; isolate=[]
            for digit in DIGITS:
                for i,angle in enumerate((42,48,34),1):
                    name=f"{digit}.{i:02d}.{side}"
                    b=rig.data.bones[name];u=(b.tail_local-b.head_local).normalized()
                    axis=u.cross(normal)
                    if axis.length<1e-5:axis=Vector((0,1,0))
                    axis=tuple(axis.normalized())
                    d=angle if digit!="thumb" else angle*.55
                    curls.append((name,axis,d))
                    extension.append((name,axis,-d*.40))
                    if digit=="index":isolate.append((name,axis,d))
            body_poses += [(f"hand_curl_{side}",curls),(f"hand_extension_{side}",extension),(f"index_isolated_{side}",isolate)]
    return body_poses

def evaluated(o):
    dep=bpy.context.evaluated_depsgraph_get()
    eo=o.evaluated_get(dep); mesh=eo.data
    arr=np.empty(len(mesh.vertices)*3,dtype=np.float32)
    mesh.vertices.foreach_get("co",arr)
    return arr.reshape(-1,3).astype(float)

def stress(rig, items, front, level="strict",dominant_groups=None,strain=None,peaks=None):
    results=[]; score=0.; passed=True
    thresholds={"p99_stretch":2.2,"p01_compress":.25,"max_stretch":8.,"collapsed_fraction":.025} if level=="strict" else {"p99_stretch":3.2,"p01_compress":.12,"max_stretch":15.,"collapsed_fraction":.05}
    ref=[]
    for o,(v,e,t) in items:
        old=measures(v,e)
        keep=old>max(1e-8,np.ptp(v[:,2])*1e-5)
        if not np.any(keep): raise FitError("No usable edges")
        e=e[keep]; old=old[keep]
        tri_old=measures(v,t)
        k=tri_old>max(1e-16,np.ptp(v[:,2])**2*1e-10)
        # Derive region labels from actual bound weights, not global
        # percentiles, so a small hand cannot hide a bad local deformation.
        labels=[]
        for g in o.vertex_groups:
            name=g.name
            if any(name.startswith(d+".") for d in DIGITS):labels.append(".".join((name.split(".")[0],name.split(".")[-1])))
            else:labels.append("body")
        local={}
        if len(set(labels))>1:
            dominant=dominant_groups if dominant_groups is not None else np.array([max(ve.groups,key=lambda g:g.weight).group for ve in o.data.vertices])
            # Bone group indices are stable because bind() creates groups in bone order.
            names,ids=np.unique(labels,return_inverse=True)
            groups=ids[dominant]
            left,right=groups[e[:,0]],groups[e[:,1]]
            local={str(name):np.flatnonzero((left==idx)&(right==idx)) for idx,name in enumerate(names) if name!="body"}
        ref.append((o,e,old,t[k],tri_old[k],local,keep))
    try:
        for name,changes in [("rest",[])]+poses(front,rig):
            pose_set(rig,changes)
            for o,e,old,t,area,local,keep in ref:
                a=evaluated(o)
                r=measures(a,e)/old
                tri=measures(a,t)/area if len(t) else np.array([1.])
                finite=bool(np.isfinite(a).all() and np.isfinite(r).all() and np.isfinite(tri).all())
                if not finite:
                    results.append({"pose":name,"mesh":o.name,"passed":False,"error":"nonfinite deformation"})
                    score+=10000; passed=False; continue
                if peaks is not None:peaks[keep]=np.maximum(peaks[keep],r)
                if strain is not None:
                    extension=np.maximum(r,1/np.maximum(r,.12))
                    np.maximum(strain,refine.strain_map(len(strain),e,extension),out=strain)
                p01,p99=np.percentile(r,[1,99])
                peak=int(np.argmax(r))
                q={"peak_edge_rest":float(old[peak]),"peak_edge_deformed":float(old[peak]*r[peak]),"peak_edge_vertices":e[peak].tolist(),"pose":name,"mesh":o.name,"p99_stretch":float(p99),"p01_compress":float(p01),
                   "max_stretch":float(r.max()),"collapsed_fraction":float(np.mean(tri<.08)),
                   "finite":finite}
                q["passed"]=bool(p99<=thresholds["p99_stretch"] and p01>=thresholds["p01_compress"] and r.max()<=thresholds["max_stretch"] and q["collapsed_fraction"]<=thresholds["collapsed_fraction"])
                local_metrics={}
                for label,ix in local.items():
                    if len(ix)<8:continue
                    low,high=np.percentile(r[ix],[1,99])
                    lp=bool(high<=thresholds["p99_stretch"]*1.25 and low>=thresholds["p01_compress"]*.85)
                    local_metrics[label]={"edges":len(ix),"p01_compress":float(low),"p99_stretch":float(high),"passed":lp}
                    q["passed"] &= lp
                    score+=max(0,float(high)-1)*.025+max(0,1-float(low))*.025
                if local_metrics:q["digit_metrics"]=local_metrics
                score+=float(np.mean(np.abs(np.log(np.clip(r,1e-6,1e6)))))+max(0,p99-1)*.3+max(0,1-p01)*.3+max(0,float(r.max())-1)*.055+q["collapsed_fraction"]*4+ (0 if q["passed"] else 10)
                passed &= q["passed"]; results.append(q)
    finally: pose_set(rig,[])
    return bool(passed),float(score),results,thresholds

def check_seams(o,joined,w):
    """The stretch test follows edges, and no edge crosses a seam."""
    gap=joined.mismatch(w)
    if gap>1e-6:raise FitError("Weights differ across a UV seam in "+o.name)
    return {"split_vertices":joined.split,"max_weight_difference":gap}

def transfer(body_v,body_w,v,bones,edges,height):
    kd=KDTree(len(body_v))
    for i,p in enumerate(body_v): kd.insert(p,i)
    kd.balance()
    raw=np.zeros((len(v),body_w.shape[1]),np.float32); far=0
    for i,p in enumerate(v):
        found=kd.find_n(p,min(4,len(body_v)))
        if found[0][2]>.15*height: far+=1
        factors=np.array([1/max(d,height*.0001)**2 for _,_,d in found]); factors/=factors.sum()
        raw[i]=sum(body_w[j]*f for (_,j,_),f in zip(found,factors))
    if far>max(5,.02*len(v)):
        raise FitError("Separate mesh contains too many vertices far from the body")
    g,mask,_=geometry_weights(v,bones,edges,height=height)
    return sanitize(raw,g,mask),mask

def check_rigid(rig,items,front,height):
    """A rigid object must follow its bone exactly in every test pose."""
    worst={o.name:0. for o,_,_ in items}
    try:
        for _,changes in [("rest",[])]+poses(front,rig):
            pose_set(rig,changes)
            for o,rest,bone in items:
                p=rig.pose.bones[bone]
                worst[o.name]=max(worst[o.name],parts.deviation(rest,evaluated(o),np.array(p.matrix@p.bone.matrix_local.inverted())))
    finally:pose_set(rig,[])
    for o,rest,_ in items:
        if not worst[o.name]<=1e-4*max(height,float(np.abs(rest).max())):raise FitError("Rigid object changed shape: "+o.name)
    return worst

def export_files(rig,meshes,stage,formats,save_blend=True):
    bpy.ops.object.select_all(action="DESELECT")
    for o in [rig]+meshes:o.select_set(True)
    bpy.context.view_layer.objects.active=rig
    if "blend" in formats and save_blend:
        try: bpy.ops.file.pack_all()
        except RuntimeError: pass
        bpy.ops.wm.save_as_mainfile(filepath=str(stage/"character.blend"))
    if "fbx" in formats:
        bpy.ops.export_scene.fbx(filepath=str(stage/"character.fbx"),use_selection=True,add_leaf_bones=False,
            bake_anim=False,path_mode="COPY",embed_textures=True,object_types={"MESH","ARMATURE"})
    if "glb" in formats:
        bpy.ops.export_scene.gltf(filepath=str(stage/"character.glb"),export_format="GLB",use_selection=True,export_animations=False)
    for f in formats:
        p=stage/("character."+f)
        if f=="blend" and not save_blend:continue
        if not p.exists() or p.stat().st_size==0: raise RuntimeError("Export missing: "+f)

def vertex_snapshot(objects,bones):
    byname={b.name:i for i,b in enumerate(bones)}
    count=sum(len(o.data.vertices) for o in objects)
    xyz=np.empty((count,3),float)
    indices=np.zeros((count,4),np.uint16)
    values=np.zeros((count,4),np.float32)
    start=0
    for o in objects:
        n=len(o.data.vertices)
        coords=np.empty(n*3,np.float32)
        o.data.vertices.foreach_get("co",coords)
        M=np.asarray(o.matrix_world)
        xyz[start:start+n]=coords.reshape(-1,3)@M[:3,:3].T+M[:3,3]
        lut={g.index:byname[g.name] for g in o.vertex_groups if g.name in byname}
        for ve in o.data.vertices:
            k=0
            for g in ve.groups:
                if g.group not in lut or g.weight<=0:continue
                if k>=4:raise FitError("Too many active influences")
                indices[start+ve.index,k]=lut[g.group]
                values[start+ve.index,k]=g.weight
                k+=1
        start+=n
    return xyz,(indices,values)

def dense_rows(snapshot,rows,width):
    ids,values=snapshot
    result=np.zeros((len(rows),width),np.float32)
    np.add.at(result,(np.arange(len(rows))[:,None],ids[rows]),values[rows])
    return result

def verify_exports(stage,formats,bones,snapshot,height,controlled=False,front=-1,level="strict",rigid=()):
    results=[]
    expected={b.name:b.parent for b in bones}
    source_v,source_w=snapshot
    kd=KDTree(len(source_v))
    for i,p in enumerate(source_v):kd.insert(p,i)
    kd.balance()
    for f in formats:
        path=stage/("character."+f)
        bpy.ops.wm.read_factory_settings(use_empty=True)
        if f=="blend": bpy.ops.wm.open_mainfile(filepath=str(path),load_ui=False)
        elif f=="fbx": bpy.ops.import_scene.fbx(filepath=str(path),use_anim=True,use_image_search=False)
        elif f=="glb": bpy.ops.import_scene.gltf(filepath=str(path))
        arms=[o for o in bpy.context.scene.objects if o.type=="ARMATURE"]
        if len(arms)!=1: raise FitError("Reimport: expected one armature in "+f)
        arm=arms[0]
        actual={}
        for b in arm.data.bones:
            if not b.use_deform:continue
            p=b.parent
            while p and not p.use_deform:p=p.parent
            actual[b.name]=p.name if p else None
        if actual!=expected: raise FitError("Reimport: hierarchy mismatch in "+f)
        if controlled and f=="blend":
            controls={b.name for b in arm.data.bones if not b.use_deform}
            if controls!=set(CONTROL_NAMES):raise FitError("Reimport: missing or deforming controls")
            if sum(c.type=="IK" for p in arm.pose.bones for c in p.constraints)!=4:raise FitError("Reimport: IK constraints missing")
        else:
            controls={b.name for b in arm.data.bones if not b.use_deform}
            # Some importers mark leaf or skeleton joints non-deforming; all
            # requested names were validated above.

        bpy.context.view_layer.update()
        head_deviation=max((arm.matrix_world@arm.data.bones[b.name].head_local-Vector(b.head)).length for b in bones)
        if head_deviation>height*.002:raise FitError("Reimport: bone head discrepancy in "+f)
        shapes={b.custom_shape for b in arm.pose.bones if b.custom_shape}
        count=0; imported=[]
        for o in bpy.context.scene.objects:
            if o.type!="MESH" or o in shapes: continue
            if not any(m.type=="ARMATURE" and m.object==arm for m in o.modifiers):
                raise FitError("Reimport: unbound mesh in "+f)
            imported.append(o)
            bonegroups={g.index for g in o.vertex_groups if g.name in actual}
            for v in o.data.vertices:
                weights=[g.weight for g in v.groups if g.group in bonegroups and g.weight>0]
                if not 1<=len(weights)<=4 or not all(math.isfinite(w) for w in weights) or abs(sum(weights)-1)>1e-3:
                    raise FitError("Reimport: invalid weight sum or influence count in "+f)
                if len(weights)>1 and o.name in rigid:raise FitError("Reimport: rigid object has several influences in "+f)
                count+=1
        if count<100: raise FitError("Reimport: no usable skinned mesh in "+f)
        iv,iw=vertex_snapshot(imported,bones)
        # Deterministic stratified sample, with all vertices used on small meshes.
        sample=np.unique(np.linspace(0,len(iv)-1,min(len(iv),3000),dtype=int))
        max_pos=max_l1=0.
        comparisons=[]
        for idx in sample:
            near=kd.find_n(iv[idx],min(8,len(source_v)))
            minimum=near[0][2]
            eligible=[j for _,j,d in near if d<=max(minimum+height*.00003,height*.00005)]
            comparisons.append(eligible)
            max_pos=max(max_pos,minimum)
        offsets=np.cumsum([0]+[len(row) for row in comparisons])
        src=dense_rows(source_w,np.concatenate(comparisons),len(bones))
        dst=dense_rows(iw,sample,len(bones))
        errors=np.abs(src-np.repeat(dst,np.diff(offsets),axis=0)).sum(axis=1)
        max_l1=float(np.minimum.reduceat(errors,offsets[:-1]).max())
        del src,dst,iv,iw
        if max_pos>height*.0005 or max_l1>.035:raise FitError("Reimport: position/weight fidelity discrepancy in "+f)
        record={"format":f,"bones":len(actual),"control_bones":len(controls) if f=="blend" else 0,"weighted_vertices":count,"sampled_fidelity_vertices":len(sample),
                        "max_bone_head_deviation":head_deviation,"max_sample_position_deviation":max_pos,
                        "max_sample_weight_l1_deviation":max_l1,"status":"PASS"}
        if controlled and f=="blend":
            control_test=validate_controls(arm,[(o,read_mesh(o)) for o in imported if o.name not in rigid],height,front,level)
            if not control_test["passed"]:raise FitError("Reimport: animation control behavior changed")
            record["control_roundtrip"]=control_test
        results.append(record)
    return results

def run(args,report):
    # Reimport the pristine source between attempts, including after failed control creation.
    import copy
    initial=copy.deepcopy(report)
    history=[]
    for skip in range(3):
        if skip:
            report.clear()
            report.update(copy.deepcopy(initial))
            log("Retrying with a different measured joint placement")
        report["repair_history"]=history
        try:
            return solve(args,report,skip)
        except FitError as exc:
            if report.get("refinement",{}).get("accepted") and not any(args.output.iterdir()):
                args.skip_refinement=True
                cause=str(exc)
                report.clear();report.update(copy.deepcopy(initial))
                report["warnings"].append("Refinement rolled back: "+cause)
                report["repair_history"]=history
                log("Restoring the original validated weights")
                return solve(args,report,skip)
            if not report.get("adaptive_solution") or skip==2 or args.method!="auto":raise
            history.append(dict(method=report["adaptive_solution"],reason=str(exc),
                                review_joints=report.get("review_joints",[])))
            if any(args.output.iterdir()):raise

def solve(args,report,skip):
    log("Importing "+str(args.input))
    from preserve import digest
    if args.input.suffix.lower() in ('.fbx','.glb') and args.input.suffix.lower()[1:] in args.formats:
        args.original_hash=digest(args.input)
    rigid={}
    def choose(found):
        treat,skipped=parts.resolve([o.name for o in found],args.rigid,args.ignore)
        rigid.update((o,treat[o.name]) for o in found if o.name in treat)
        report["ignored_objects"]=skipped
        return [o for o in found if o.name not in skipped]
    meshes=import_model(args.input,choose if args.rigid or args.ignore else None)
    if meshes is None:
        if args.rigid or args.ignore:raise parts.PartError("This file already has a skeleton, which is preserved. Remove --rigid and --ignore.")
        from preserve import preserve
        return preserve(args,report)
    body,data=select_body([o for o in meshes if o not in rigid])
    data.update((o,read_mesh(o)) for o in rigid)
    v,e,t=data[body]
    report["body_mesh"]=body.name
    report["mesh_stats"]=[{"name":o.name,"vertices":len(data[o][0]),"triangles":len(data[o][2])} for o in meshes]
    log("Fitting anatomical skeleton")
    markers,marker_matrix=load_markers(args.markers,args.input) if args.markers else ({},None)
    report["marker_mode"]={"enabled":bool(markers),"provided_count":len(markers),"provided_names":sorted(markers)}
    style=None
    measurements=[]
    if not markers and args.hands!="required" and args.method!="heat":
        for m in adaptive.frames(v,args.orientation=="auto"):
            vv=v@m.T
            info=adaptive.measure(vv)
            if not info:continue
            options=[]
            if relaxed.profile(vv)==info[0]:options.append("prior")
            options.extend(("measured","local"))
            for mode in options:
                try:
                    if mode=="prior":
                        bones,notes=relaxed.landmarks(vv,info[0])
                        unit=bones;chart=vv
                    else:
                        bones,notes,unit=adaptive.fit(info,vv,mode=="local")
                        chart=info[1]
                    containment=check_bones_inside(vv,t,bones,notes["height"])
                    measurements.append(dict(method=mode,inside=containment["inside_fraction"],
                        weak_segments=[n for n,k in containment["samples_inside_per_bone"].items() if k<3]))
                    if not containment["passed"]:continue
                    if skip:
                        skip-=1
                        continue
                    report["adaptive_solution"]=mode
                    style=info[0]
                    break
                except FitError as exc:measurements.append(dict(method=mode,reason=str(exc)))
            if style:
                report["orientation"]={"mode":args.orientation,"rotated":not np.array_equal(m,np.eye(3)),"rotation_matrix":m.tolist()}
                if not np.array_equal(m,np.eye(3)):
                    for o,(ov,oe,ot) in list(data.items()):
                        o.data.transform(Matrix(m.tolist()).to_4x4());o.data.update()
                        data[o]=(ov@m.T,oe,ot)
                break
    report["fitting_trials"]=measurements
    if not style:
        if report["repair_history"]:
            last=report["repair_history"][-1]
            report["review_joints"]=last["review_joints"]
            raise FitError(last["reason"])
        bones,notes,containment=orient_and_fit(body,data,report,args.orientation,args.hands,markers,marker_matrix)
    v,e,t=data[body]
    report["fit"]=notes
    report["skeleton"]=[{"name":b.name,"parent":b.parent,"head":b.head.tolist(),"tail":b.tail.tolist(),"region":b.region} for b in bones]
    report["skeleton_containment"]=containment
    if not report["skeleton_containment"]["passed"]: raise FitError("Bone containment check failed; mesh may be open or joints outside surface")
    names=[b.name for b in bones]
    rigid={o:(parts.find_bone(bone,names) if bone else None) for o,bone in rigid.items()}
    rig=create_rig(bones)
    if style:rig["relaxed_arms"]=style
    front=1 if notes["front_axis"]=="+Y" else -1
    align_chain_rolls(rig,notes["height"],front)
    # Weights are solved on sv/se, where seam copies are one vertex, and
    # expanded to the real mesh whenever Blender needs them.
    joined=weld(v)
    sv=joined.vertices(v)
    se,edge_lookup=joined.edges(e)
    if joined.split:log(f"Joining {joined.split} seam vertices for weighting")
    # Finish the native solver before allocating geometry and diffusion buffers.
    raw_heat=None
    if not style and args.method!="geometry":
        try:
            log("Generating Blender heat weights")
            raw_heat=heat(body,rig,bones,v,t,joined)
        except Exception as exc:
            if args.method=="heat":raise FitError("Heat-only method could not solve weights") from exc
            report["warnings"].append("Heat unavailable: "+str(exc))
    log("Generating geometry and topology-smoothed skin weights")
    if style:
        geo,mask,primary=relaxed.weights(joined.vertices(chart),unit,style,se)
    else:
        geo,mask,primary=geometry_weights(sv,bones,se)
    primary=joined.expand(primary)
    def candidates():
        nonlocal raw_heat
        if style:
            yield "anatomical_blend",geo
            if chosen is None:
                # Expand the local support by one edge, then diffuse within it.
                for start in range(0,len(se),16384):
                    a,b=se[start:start+16384].T
                    np.logical_or.at(mask,a,geo[b]>0)
                    np.logical_or.at(mask,b,geo[a]>0)
                for step,result in smooth_series(geo,se,mask,geo,(3,9,18)):
                    yield "repair_"+str(step),result
            return
        seed,base="geometry",geo
        if raw_heat is not None:
            base=np.empty_like(raw_heat)
            for first in range(0,len(sv),8192):
                sl=slice(first,first+8192)
                base[sl]=sanitize(raw_heat[sl],geo[sl],mask[sl])
            raw_heat=None
            seed="heat_masked"
        if args.method!="heat":yield "geometry",geo
        if seed=="heat_masked":
            yield seed,base
            if args.method!="heat":
                hybrid=np.empty_like(geo)
                for start in range(0,len(sv),8192):
                    sl=slice(start,start+8192)
                    hybrid[sl]=sanitize(.65*base[sl]+.35*geo[sl],geo[sl],mask[sl])
                yield "hybrid",hybrid
                del hybrid
        for step,result in smooth_series(base,se,mask,geo):
            yield seed+"_smooth_"+str(step),result
    chosen=None
    report["candidates"]={}
    for name,w in candidates():
        log("Stress testing "+name)
        q=verify(w,mask)
        if any(q[k] for k in ("nonfinite","unweighted","bad_sums","negative","excess_influences","outside_local_mask")):
            report["candidates"][name]={"passed":False,"weights":q}; continue
        bind(body,rig,bones,joined.expand(w))
        strain=np.zeros(len(v),np.float32)
        ok,score,records,thresholds=stress(rig,[(body,data[body])],front,args.validation,joined.expand(w.astype(np.float32,copy=False).argmax(1)) if len(bones)>21 else None,strain)
        report["candidates"][name]={"passed":ok,"score":score,"weights":q,"poses":records}
        if ok and (chosen is None or score<chosen[0]): chosen=(score,name,w,joined.peak(strain))
    report["thresholds"]=thresholds if "thresholds" in locals() else {}
    if chosen is None:
        failed=[p for c in report["candidates"].values() for p in c.get("poses",[]) if not p.get("passed")]
        if failed:
            worst=max(failed,key=lambda p:p.get("max_stretch",0))
            joints=sorted({bones[primary[i]].name for i in worst.get("peak_edge_vertices",[])})
            report["review_joints"]=joints
            raise FitError("Check "+", ".join(joints)+" during "+worst["pose"]+". Adjust joint placement in Advanced.")
        raise FitError("No skinning candidate passed all deformation checks")
    del geo,candidates
    baseline_score,name,w,strain=chosen
    base_records=report["candidates"][name]["poses"]
    previous=refine.summarize(base_records)
    if args.method=="auto" and not getattr(args,"skip_refinement",False) and previous["peak"]>1.6:
        log("Refining high-strain joints")
        if style:
            for start in range(0,len(se),16384):
                a,b=se[start:start+16384].T
                np.logical_or.at(mask,a,w[b]>0)
                np.logical_or.at(mask,b,w[a]>0)
        trial=refine.proposal(sv,se,w,mask,strain)
        original=name
        for attempt in range(2):
            label="strain_refinement" if attempt==0 else "protected_refinement"
            check=verify(trial,mask)
            if not all(check[k]==0 for k in ("nonfinite","unweighted","bad_sums","negative","excess_influences","outside_local_mask")):break
            bind(body,rig,bones,joined.expand(trial))
            peaks=np.zeros(len(e),np.float32)
            passed,new_score,poses_checked,_=stress(rig,[(body,data[body])],front,args.validation,peaks=peaks)
            report["candidates"][label]=dict(passed=passed,score=new_score,weights=check,poses=poses_checked)
            if not passed:break
            current=refine.summarize(poses_checked)
            accepted=(new_score<baseline_score and current["peak"]<=previous["peak"] and
                      current["p99"]<=previous["p99"]*1.01 and current["collapse"]<=previous["collapse"]+.0001)
            report["refinement"]=dict(accepted=bool(accepted),base=original,candidate=label,before=previous,trial=current,
                  changed=int(np.count_nonzero(joined.expand(np.max(abs(w-trial),axis=1))>1e-6)))
            if accepted:
                name=label
                w=trial
                break
            if attempt or current["peak"]<=previous["peak"]:break
            trial=refine.protect(w,trial,se,edge_peak(peaks,edge_lookup,len(se)),previous["peak"])
        del trial
    report["selected_method"]=name
    w=joined.expand(w);mask=joined.expand(mask)
    report["seams"]={body.name:check_seams(body,joined,w)}
    bind(body,rig,bones,w)
    report["weight_checks"]={body.name:verify(w,mask)}
    digit_regions=np.array([b.region for b in bones])
    digit_primary=digit_regions[primary]
    digit_checks={}
    for label in sorted(set(digit_primary)):
        if not label.startswith("digit."):continue
        ix=digit_primary==label
        other=np.char.startswith(digit_regions,"digit.")&(digit_regions!=label)
        leakage=w[ix][:,other].sum(axis=1)
        digit_checks[label]={"vertices":int(ix.sum()),"vertices_with_cross_digit_weights":int(np.count_nonzero(leakage>1e-7)),
                             "maximum_cross_digit_weight":float(leakage.max(initial=0.))}
    report["digit_isolation"]=digit_checks
    if any(q["vertices_with_cross_digit_weights"] for q in digit_checks.values()):
        raise FitError("Cross-digit weight isolation check failed")
    for o in meshes:
        if o==body or o in rigid: continue
        ov,oe,_=data[o]
        log("Transferring weights to "+o.name)
        part=weld(ov)
        ow,om=transfer(sv,joined.vertices(w),part.vertices(ov),bones,part.edges(oe)[0],notes["height"])
        ow=part.expand(ow);om=part.expand(om)
        report["seams"][o.name]=check_seams(o,part,ow)
        q=verify(ow,om)
        report["weight_checks"][o.name]=q
        if any(q[k] for k in ("nonfinite","unweighted","bad_sums","negative","excess_influences","outside_local_mask")): raise FitError("Weight validation failed: "+o.name)
        bind(o,rig,bones,ow)
        del ow,om
    for o,bone in rigid.items():
        near,gap=parts.nearest_bone(data[o][0],v,w,bones,notes["height"])
        rigid[o]=bone or near
        log("Keeping "+o.name+" rigid on "+rigid[o])
        ow=parts.rigid_weights(len(data[o][0]),names.index(rigid[o]),len(bones))
        report["weight_checks"][o.name]=verify(ow,ow>0,1)
        report.setdefault("rigid_objects",[]).append({"name":o.name,"bone":rigid[o],"chosen_by":"option" if bone else "nearest body weights",
            "vertices":len(ow),"distance_from_body":gap})
        bind(o,rig,bones,ow)
        del ow
    soft=[o for o in meshes if o not in rigid]
    del chosen,w,mask
    log("Testing all bound meshes together")
    ok,score,records,thresholds=stress(rig,[(o,data[o]) for o in soft],front,args.validation)
    report["final_pose_tests"]=records; report["final_score"]=score
    if not ok: raise FitError("Final deformation validation failed")
    if rigid:
        worst=check_rigid(rig,[(o,data[o][0],bone) for o,bone in rigid.items()],front,notes["height"])
        for row in report["rigid_objects"]:row["max_posed_deviation"]=worst[row["name"]]
    log("Auditing posed cross-region overlaps")
    report["overlap_audit"]=audit(rig,body,v,joined.triangles(t),primary,bones,front,pose_set,poses,evaluated,args.collision)
    if not report["overlap_audit"]["passed"]:raise FitError("Strict cross-region overlap audit failed")
    stage=args.output/".staging"; stage.mkdir()
    try:
        log("Exporting deform-only interchange files")
        snapshot=vertex_snapshot(meshes,bones)
        export_files(rig,meshes,stage,args.formats,save_blend=args.rig=="deform")
        if args.rig=="controls":
            log("Building native IK/FK controls and calibrating poles")
            report["control_calibration"]=build_controls(rig,notes["height"],front,meshes)
            log("Testing IK reaches, FK switches and bind-pose preservation")
            report["control_validation"]=validate_controls(rig,[(o,data[o]) for o in soft],notes["height"],front,args.validation)
            if not report["control_validation"]["passed"]:raise FitError("Animation control validation failed; rig not released")
            if "blend" in args.formats:
                try:bpy.ops.file.pack_all()
                except RuntimeError:pass
                # Keep armature active in pose mode when opening Blender.
                bpy.context.view_layer.objects.active=rig;rig.select_set(True)
                for screen in bpy.data.screens:
                    for area in screen.areas:
                        if area.type=="VIEW_3D":
                            from mathutils import Quaternion
                            rv=area.spaces.active.region_3d
                            rv.view_location=Vector((v.min(0)+v.max(0))*.5);rv.view_distance=notes["height"]*1.85
                            rv.view_rotation=Quaternion((1,0,0),math.pi/2);rv.view_perspective="ORTHO"
                bpy.ops.object.mode_set(mode="POSE")
                bpy.ops.pose.select_all(action="DESELECT")
                bpy.ops.wm.save_as_mainfile(filepath=str(stage/"character.blend"))
                bpy.ops.object.mode_set(mode="OBJECT")
        log("Reopening exports to verify hierarchy and weights")
        report["export_verification"]=verify_exports(stage,args.formats,bones,snapshot,notes["height"],args.rig=="controls",front,args.validation,{o.name for o in rigid})
        for f in args.formats: (stage/("character."+f)).replace(args.output/("character."+f))
        stage.rmdir()
    except Exception:
        shutil.rmtree(stage,ignore_errors=True)
        for f in args.formats: (args.output/("character."+f)).unlink(missing_ok=True)
        raise
    report["status"]="PASS"; report["exports"]=["character."+f for f in args.formats]

def list_parts(args):
    """Print the objects of a file and a suggested treatment. Writes nothing."""
    fixed={}
    def choose(found):
        treat,skipped=parts.resolve([o.name for o in found],args.rigid,args.ignore)
        fixed.update(treat)
        for o in found:
            if o.name in skipped:log(f'PART "{o.name}" | {len(o.data.vertices)} vertices | ignored')
        return [o for o in found if o.name not in skipped]
    meshes=import_model(args.input,choose)
    if meshes is None:return log("This file already has a skeleton, which is preserved. --rigid and --ignore do not apply.")
    # A floor or banner can be larger than the body, so prefer objects whose name suggests nothing.
    others=[o for o in meshes if o.name not in fixed]
    body,_=select_body([o for o in others if not parts.suggest(o.name,False,0).startswith("--")] or others)
    data={o:read_mesh(o) for o in meshes};v=data[body][0]
    for o in meshes:
        if o.name in fixed:text="rigid on "+(fixed[o.name] or "the nearest bone")
        else:text=parts.suggest(o.name,o==body,0 if o==body else parts.far_fraction(data[o][0],v,np.ptp(v,axis=0).max()))
        log(f'PART "{o.name}" | {len(o.data.vertices)} vertices | {text}')

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--input",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--formats",nargs="+",choices=["blend","fbx","glb"],default=["blend","fbx","glb"])
    parser.add_argument("--method",choices=["auto","geometry","heat"],default="auto")
    parser.add_argument("--validation",choices=["strict","relaxed"],default="strict")
    parser.add_argument("--hands",choices=["auto","required","body"],default="auto")
    parser.add_argument("--orientation",choices=["auto","preserve"],default="auto")
    parser.add_argument("--collision",choices=["report","strict","off"],default="strict")
    parser.add_argument("--markers",type=Path)
    parser.add_argument("--rig",choices=["controls","deform"],default="controls")
    parser.add_argument("--rigid",action="append",default=[])
    parser.add_argument("--ignore",action="append",default=[])
    parser.add_argument("--list-parts",action="store_true")
    args=parser.parse_args(sys.argv[sys.argv.index("--")+1:])
    args.input=args.input.resolve(); args.output=args.output.resolve()
    if args.list_parts:
        try:return list_parts(args)
        except Exception as ex:
            log("REJECTED: "+str(ex)); raise SystemExit(2)
    args.formats=list(dict.fromkeys(args.formats))
    args.output.mkdir(parents=True,exist_ok=True)
    if any(args.output.iterdir()): raise RuntimeError("Output job directory must be empty")
    report={"version":VERSION,"input":str(args.input),"status":"FAIL","warnings":[],
            "validation_profile":args.validation,"exports":[],
            "limits":["Finger articulation requires separated digit contours. No jaw, eye or twist bones.",
                      "Numeric deformation checks are not anatomical certification.",
                      "Limited cross-region overlap audit; full self-intersection and cloth penetration are not verified."]}
    report["blender_version"]=bpy.app.version_string
    if bpy.app.version[:2]!=TESTED_BLENDER:
        report["warnings"].append("Tested with Blender %d.%d only; this job used "%TESTED_BLENDER+bpy.app.version_string)
    report["blender_threads"]=int(sys.argv[sys.argv.index("-t")+1]) if "-t" in sys.argv else None
    start=time.monotonic()
    try: run(args,report)
    except Exception as ex:
        report["error"]=str(ex); log("REJECTED: "+str(ex)); traceback.print_exc()
    finally:
        report["seconds"]=round(time.monotonic()-start,3)
        (args.output/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    log("RESULT "+report["status"])
    if report["status"]!="PASS": raise SystemExit(2)
if __name__=="__main__": main()
