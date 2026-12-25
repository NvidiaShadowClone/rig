"""Non-deforming animation controls, native Blender IK, and pose validation."""
import math
import bpy
import numpy as np
from mathutils import Vector, Matrix, Quaternion
from fit import FitError

LIMBS=tuple((kind,side,f"{a}.{side}",f"{b}.{side}",f"{c}.{side}",f"CTRL_{target}.{side}",f"CTRL_{pole}.{side}",f"IK_{kind}_{side}")
    for side in ("L","R") for kind,a,b,c,target,pole in (("arm","upper_arm","forearm","hand","hand_ik","elbow_pole"),("leg","thigh","shin","foot","foot_ik","knee_pole")))
CONTROL_NAMES=("CTRL_root","CTRL_hips")+tuple(n for limb in LIMBS for n in limb[5:7])

def update(rig):
    rig.update_tag();bpy.context.view_layer.update()

def unit(v):
    if v.length<1e-10:raise FitError("Zero-length direction in IK chain")
    return v.normalized()

def perpendicular(v,axis):return v-axis*v.dot(axis)

def angle_delta(a,b):
    q=a.to_quaternion().rotation_difference(b.to_quaternion())
    return min(q.angle,2*math.pi-q.angle)

def facing(bend,front,kind):
    """1 for a knee bent straight forward or an elbow straight back, -1 for the opposite."""
    return bend.y*front*(1 if kind=="leg" else -1)/max(bend.length,1e-12)

def chain_geometry(rig,upper,lower,front,kind,H):
    a=rig.data.bones[upper].head_local.copy(); b=rig.data.bones[lower].head_local.copy();c=rig.data.bones[lower].tail_local.copy()
    chord=unit(c-a); bend=perpendicular(b-a,chord)
    if bend.length<.000015*H:
        fallback=Vector((0,front*(1 if kind=="leg" else -1),0))
        bend=perpendicular(fallback,chord)
        if bend.length<.1:bend=perpendicular(Vector((0,0,-1)),chord)
    normal=unit(bend)
    length=(b-a).length+(c-b).length
    pole=b+normal*max(length*.65,.08*H)
    return a,b,c,chord,normal,length,pole

def hinge_limits(upper_axis,lower_axis,hinge,kind):
    """Flexion range from the bind pose. align_chain_rolls sets the hinge to
    chord x bend, so flexing toward the pole is always a negative turn."""
    rest_bend=math.atan2(hinge.dot(upper_axis.cross(lower_axis)),upper_axis.dot(lower_axis))
    limit=math.radians(150 if kind=="arm" else 145)
    return max(-math.pi,-limit-rest_bend),min(math.pi,math.radians(4)-rest_bend)

def shape(name,kind,collection):
    mesh=bpy.data.meshes.new(name)
    if kind=="ring":
        v=[(math.cos(i*math.tau/32),0,math.sin(i*math.tau/32)) for i in range(32)]
        e=[(i,(i+1)%32) for i in range(32)]
    elif kind=="box":
        v=[(x,y,z) for x in (-1,1) for y in (-.55,.55) for z in (-1,1)]
        e=[(i,j) for i in range(8) for j in range(i+1,8) if sum(v[i][k]!=v[j][k] for k in range(3))==1]
    else:
        v=[(1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)]
        e=[(i,j) for i in range(6) for j in range(i+1,6) if i//2!=j//2]
    mesh.from_pydata(v,e,[]);mesh.update()
    o=bpy.data.objects.new(name,mesh);collection.objects.link(o)
    o.hide_render=True;o.hide_set(True)
    return o

def move_control(rig,name,delta):
    pb=rig.pose.bones[name]
    pb.location=pb.bone.matrix_local.to_3x3().inverted()@Vector(delta)
    update(rig)

def reset(rig):
    for p in rig.pose.bones:p.matrix_basis=Matrix.Identity(4)
    update(rig)

def influence_driver(rig,constraint,prop):
    f=constraint.driver_add("influence");d=f.driver
    d.type="AVERAGE";v=d.variables.new();v.name="switch";v.type="SINGLE_PROP"
    t=v.targets[0];t.id=rig;t.data_path=f'["{prop}"]'

def set_switch(rig,prop,value):
    rig[prop]=float(value);update(rig)

def calibrate(rig,ik,upper,lower,target,geometry,H):
    a,b,c,chord,normal,length,pole=geometry
    rest_up=rig.data.bones[upper].matrix_local.copy();rest_low=rig.data.bones[lower].matrix_local.copy()
    target_pb=rig.pose.bones[target]
    # Evaluate matrices at rest and the pole direction with a retracted goal.
    # Search the angle numerically using Blender's actual solver, not a
    # memorized pole-angle convention that changes with bone roll.
    delta=-chord*(.15*length)
    ik.influence=1.
    def metric(theta):
        ik.pole_angle=float((theta+math.pi)%(2*math.pi)-math.pi);target_pb.location=(0,0,0);update(rig)
        p,q=rig.pose.bones[upper],rig.pose.bones[lower]
        rest_pos=max((p.head-a).length,(p.tail-b).length,(q.tail-c).length)
        rest_angle=max(angle_delta(p.matrix,rest_up),angle_delta(q.matrix,rest_low))
        target_pb.location=target_pb.bone.matrix_local.to_3x3().inverted()@delta;update(rig)
        end=rig.pose.bones[lower].tail.copy()
        head=rig.pose.bones[upper].head.copy();mid=rig.pose.bones[upper].tail.copy()
        bend=perpendicular(mid-head,unit(end-head))
        desired=perpendicular(pole-head,unit(end-head))
        alignment=unit(bend).dot(unit(desired)) if min(bend.length,desired.length)>1e-7 else -1.
        error=(end-(c+delta)).length
        # Prioritize preserving bind pose, then reaching the intended
        # side of the pole plane in a bent configuration.
        score=rest_pos/H*400+rest_angle*3+error/H*100+max(0.,1-alignment)*.80
        return score,rest_pos,rest_angle,alignment,error
    steps=np.linspace(-math.pi,math.pi,25)[:-1]
    pairs=[(metric(float(x)),float(x)) for x in steps]
    val,theta=min(pairs,key=lambda p:p[0][0])
    for span in (math.pi/12,math.pi/72,math.pi/360):
        pairs=[(metric(x),x) for x in np.linspace(theta-span,theta+span,9)]
        val,theta=min(pairs,key=lambda p:p[0][0])
    theta=(theta+math.pi)%(2*math.pi)-math.pi
    target_pb.location=(0,0,0);ik.pole_angle=theta;update(rig)
    val=metric(theta);target_pb.location=(0,0,0);update(rig)
    return {"pole_angle_degrees":math.degrees(theta),"rest_joint_delta":val[1],"rest_rotation_delta_degrees":math.degrees(val[2]),
            "pole_alignment":val[3],"calibration_reach_error":val[4]}

def build_controls(rig,height,front,meshes):
    H=height
    # Store deform rest poses before adding roots/controls.
    original={b.name:b.matrix_local.copy() for b in rig.data.bones}
    geometries={prop:chain_geometry(rig,up,low,front,kind,H) for kind,side,up,low,end,target,pole,prop in LIMBS}
    bpy.ops.object.select_all(action="DESELECT");rig.select_set(True);bpy.context.view_layer.objects.active=rig
    bpy.ops.object.mode_set(mode="EDIT");eb=rig.data.edit_bones
    pelvic=eb["pelvis"];ph=pelvic.head.copy();floor=min(b.head.z for b in eb)
    def new(name,head,tail,parent=None,roll=None):
        b=eb.new(name);b.head=head;b.tail=tail;b.use_deform=False
        if parent:b.parent=eb[parent]
        if roll is not None:b.roll=roll
        return b
    root=new("CTRL_root",(ph.x,ph.y,floor-.035*H),(ph.x,ph.y,floor+.065*H))
    hips=new("CTRL_hips",pelvic.head.copy(),pelvic.tail.copy(),"CTRL_root",pelvic.roll)
    pelvic.parent=hips;pelvic.use_connect=False
    for kind,side,up,low,end,target,pole,prop in LIMBS:
        b=eb[end]
        new(target,b.head.copy(),b.tail.copy(),"CTRL_root",b.roll)
        p=geometries[prop][-1];new(pole,p,p+Vector((0,0,.055*H)),"CTRL_root")
    bpy.ops.object.mode_set(mode="OBJECT")
    for name,mat in original.items():
        if max(abs(rig.data.bones[name].matrix_local[i][j]-mat[i][j]) for i in range(4) for j in range(4))>H*1e-5:
            raise FitError("Adding controls altered the deform rest matrix: "+name)
    deform=rig.data.collections.new("Deform / FK")
    control=rig.data.collections.new("Animation Controls")
    for b in rig.data.bones:
        for c in list(b.collections):c.unassign(b)
        (control if not b.use_deform else deform).assign(b)
        if not b.use_deform:
            b.color.palette="THEME03" if b.name.endswith(".L") else "THEME04" if b.name.endswith(".R") else "THEME09"
        else:b.color.palette="DEFAULT"
    collection=bpy.data.collections.new("VaultLabz Control Shapes");bpy.context.scene.collection.children.link(collection)
    ring=shape("VLZ shape ring","ring",collection);box=shape("VLZ shape box","box",collection);diamond=shape("VLZ shape pole","diamond",collection)
    for p in rig.pose.bones:
        p.rotation_mode="QUATERNION"
        if p.bone.use_deform:
            p.lock_location=(True,)*3;p.lock_scale=(True,)*3
            p.ik_stretch=0.
        else:
            is_pole="_pole." in p.name
            p.custom_shape=diamond if is_pole else ring if p.name in ("CTRL_root","CTRL_hips") else box
            p.use_custom_shape_bone_size=False
            size=H*(.105 if p.name=="CTRL_root" else .075 if p.name=="CTRL_hips" else .026 if is_pole else .045)
            p.custom_shape_scale_xyz=(size,)*3;p.lock_scale=(True,)*3
            if is_pole:p.lock_rotation=(True,)*3;p.lock_rotation_w=True
    rig["vaultlabz_rig_version"]="0.7.0";rig["rig_notes"]="IK switches: 1=IK, 0=direct FK, reset pose before switching unless matching manually."
    configs=[]
    for kind,side,up,low,end,target,pole,prop in LIMBS:
        rig[prop]=1.0;rig.id_properties_ui(prop).update(min=0.,max=1.,soft_min=0.,soft_max=1.,description=f"{kind.title()} {side}: 1 IK / 0 FK")
        p=rig.pose.bones[low]
        # Both lower segments have a calibrated common local Z hinge axis.
        # Keep the other IK axes locked, and bound flexion relative to the
        # measured bend already present in the bind pose.
        upper_axis=unit(rig.data.bones[up].tail_local-rig.data.bones[up].head_local)
        lower_axis=unit(rig.data.bones[low].tail_local-rig.data.bones[low].head_local)
        hinge=rig.data.bones[low].matrix_local.to_3x3().col[2].normalized()
        p.lock_ik_x=True;p.lock_ik_y=True;p.lock_ik_z=False
        p.use_ik_limit_z=True
        p.ik_min_z,p.ik_max_z=hinge_limits(upper_axis,lower_axis,hinge,kind)
        ik=p.constraints.new("IK");ik.name="VaultLabz Two-Bone IK";ik.target=rig;ik.subtarget=target;ik.pole_target=rig;ik.pole_subtarget=pole
        ik.chain_count=2;ik.use_tail=True;ik.use_stretch=False;ik.use_rotation=False;ik.iterations=128;ik.influence=0.
        rot=rig.pose.bones[end].constraints.new("COPY_ROTATION");rot.name="VaultLabz End Rotation";rot.target=rig;rot.subtarget=target
        rot.target_space="POSE";rot.owner_space="POSE";rot.mix_mode="REPLACE";rot.influence=0.
        configs.append((prop,up,low,end,target,pole,ik,rot))
    # Avoid re-evaluating the full character during pole search.
    modifiers=[m for o in meshes for m in o.modifiers if m.type=="ARMATURE"]
    before=[m.show_viewport for m in modifiers]
    for m in modifiers:m.show_viewport=False
    calibration={}
    try:
        for prop,up,low,end,target,pole,ik,rot in configs:
            calibration[prop]=calibrate(rig,ik,up,low,target,geometries[prop],H)
            ik.influence=0.;update(rig)
        for prop,up,low,end,target,pole,ik,rot in configs:
            ik.influence=1.;rot.influence=1.
            influence_driver(rig,ik,prop);influence_driver(rig,rot,prop)
    finally:
        for m,value in zip(modifiers,before):m.show_viewport=value
    reset(rig);deform.is_visible=True;control.is_visible=True
    rig.show_in_front=True
    return calibration

def evaluated_mesh(o):
    dep=bpy.context.evaluated_depsgraph_get();obj=o.evaluated_get(dep);mesh=obj.data
    a=np.empty(len(mesh.vertices)*3,dtype=np.float32);mesh.vertices.foreach_get("co",a)
    return a.reshape(-1,3).astype(float)

def validate_controls(rig,items,height,front,level="strict"):
    H=height
    reset(rig)
    for limb in LIMBS:set_switch(rig,limb[-1],1.)
    records=[];passed=True
    # Bends set by the user or a lowered-arm profile are reported, not rejected.
    allowed=rig.get("unchecked_bends","").split(",");relaxed=bool(rig.get("relaxed_arms"));wrong=[]
    rest_bones={b.name:(b.head_local.copy(),b.tail_local.copy(),b.matrix_local.copy()) for b in rig.data.bones if b.use_deform}
    rest_mesh_error=max(float(np.linalg.norm(evaluated_mesh(o)-v,axis=1).max()) for o,(v,e,t) in items)
    rest_joint_error=max(max((rig.pose.bones[n].head-a).length,(rig.pose.bones[n].tail-b).length) for n,(a,b,_) in rest_bones.items())
    rest_angle=max(angle_delta(rig.pose.bones[n].matrix,m) for n,(_,_,m) in rest_bones.items())
    rest={"mesh_max_delta":rest_mesh_error,"joint_max_delta":rest_joint_error,"rotation_max_degrees":math.degrees(rest_angle)}
    rest["passed"]=bool(rest_mesh_error<=.0015*H and rest_joint_error<=.001*H and rest_angle<math.radians(3.))
    passed &= rest["passed"]
    def load_test(name,goal,up,low,kind,side,prop,other=None):
        p=rig.pose.bones[low];target=rig.pose.bones[goal]
        err=(p.tail-target.head).length
        lengths=[abs(rig.pose.bones[n].length-rig.data.bones[n].length) for n in (up,low)]
        opposite=low[:-1]+("R" if side=="L" else "L")
        opp=(rig.pose.bones[opposite].tail-rest_bones[opposite][1]).length
        rec={"name":name,"reach_error":err,"bone_length_error":max(lengths),"opposite_limb_delta":opp,"meshes":[]}
        ok=err<=H*.003 and max(lengths)<=H*.001 and opp<=H*.0015
        for o,(v,e,t) in items:
            a=evaluated_mesh(o);r0=np.linalg.norm(v[e[:,0]]-v[e[:,1]],axis=1)
            ix=r0>H*1e-5
            r=np.linalg.norm(a[e[ix,0]]-a[e[ix,1]],axis=1)/r0[ix]
            finite=bool(np.isfinite(a).all() and np.isfinite(r).all())
            if not finite:ok=False;rec["meshes"].append({"mesh":o.name,"finite":False});continue
            p01,p99=np.percentile(r,[1,99]);q={"mesh":o.name,"p99_stretch":float(p99),"p01_compress":float(p01),"max_stretch":float(r.max())}
            q["passed"]=bool(p99<=(2.2 if level=="strict" else 3.2) and p01>=(.25 if level=="strict" else .12) and r.max()<=(8 if level=="strict" else 15))
            ok &= q["passed"];rec["meshes"].append(q)
        rec["passed"]=bool(ok);return rec
    try:
        for kind,side,up,low,end,target,pole,prop in LIMBS:
            a,b,c,chord,normal,length,p=chain_geometry(rig,up,low,front,kind,H)
            for label,delta in (("retract",-.18*length*chord),("offset",-.12*length*chord+.08*length*normal)):
                reset(rig);move_control(rig,target,delta)
                rec=load_test(f"{prop}_{label}",target,up,low,kind,side,prop)
                if label=="retract" and not (relaxed and kind=="arm"):
                    joint=("knee." if kind=="leg" else "elbow.")+side
                    q=rig.pose.bones[up];mid=q.tail-q.head;line=unit(rig.pose.bones[low].tail-q.head)
                    rec["rest_bend_facing"]=facing(normal,front,kind);rec["solved_bend_facing"]=facing(perpendicular(mid,line),front,kind)
                    if rec["rest_bend_facing"]<=(0 if kind=="leg" else .5) or rec["solved_bend_facing"]<=0:
                        wrong.append(joint);rec["passed"]&=relaxed or joint in allowed
                records.append(rec);passed &= rec["passed"]
            # A moved pole must rotate the bend plane without losing the goal.
            reset(rig);move_control(rig,target,-chord*.15*length)
            old_mid=rig.pose.bones[up].tail.copy()
            pole_delta=Quaternion(chord,math.radians(28))@(p-a)-(p-a)
            move_control(rig,pole,pole_delta)
            rec=load_test(prop+"_pole_move",target,up,low,kind,side,prop)
            rec["pole_joint_motion"]=(rig.pose.bones[up].tail-old_mid).length
            rec["passed"] &= rec["pole_joint_motion"]>H*.008
            records.append(rec);passed &= rec["passed"]
            # End orientation control must affect the end bone.
            reset(rig)
            targetpb=rig.pose.bones[target];targetpb.rotation_quaternion=Quaternion((0,1,0),math.radians(25));update(rig)
            orient_err=angle_delta(rig.pose.bones[end].matrix,rig.pose.bones[target].matrix)
            rec={"name":prop+"_end_rotation","rotation_error_degrees":math.degrees(orient_err),"passed":bool(orient_err<math.radians(1.))}
            records.append(rec);passed &= rec["passed"]
            # With IK disabled the moved target must not move the FK limb.
            reset(rig);set_switch(rig,prop,0.);move_control(rig,target,-chord*.12*length)
            fk_error=(rig.pose.bones[low].tail-c).length
            # Verify direct FK rotation changes the endpoint.
            rig.pose.bones[low].rotation_quaternion=Quaternion((1,0,0),math.radians(25));update(rig)
            fk_motion=(rig.pose.bones[low].tail-c).length
            rec={"name":prop+"_fk_switch","inactive_target_delta":fk_error,"fk_endpoint_motion":fk_motion,
                 "passed":bool(fk_error<=H*.001 and fk_motion>H*.015)}
            records.append(rec);passed &= rec["passed"]
            reset(rig);set_switch(rig,prop,1.)
        reset(rig)
        delta=Vector((.025*H,-.03*H,.02*H));move_control(rig,"CTRL_root",delta)
        max_err=max((rig.pose.bones[n].head-a-delta).length for n,(a,b,m) in rest_bones.items())
        rec={"name":"root_translation","max_error":max_err,"passed":bool(max_err<=H*.0015)}
        records.append(rec);passed &= rec["passed"]
        reset(rig)
        for limb in LIMBS:
            if limb[0]=="arm":set_switch(rig,limb[-1],0.)
        delta=Vector((0,0,-.025*H));move_control(rig,"CTRL_hips",delta)
        pelvis_error=(rig.pose.bones["pelvis"].head-rest_bones["pelvis"][0]-delta).length
        feet_error=max((rig.pose.bones[f"shin.{side}"].tail-rig.pose.bones[f"CTRL_foot_ik.{side}"].head).length for side in ("L","R"))
        rec={"name":"hips_move_feet_anchored","pelvis_error":pelvis_error,"foot_target_error":feet_error,"passed":bool(pelvis_error<=H*.001 and feet_error<=H*.003)}
        records.append(rec);passed &= rec["passed"]
    finally:
        reset(rig)
        for limb in LIMBS:set_switch(rig,limb[-1],1.)
    return {"passed":bool(passed),"controls":len(CONTROL_NAMES),"rest":rest,"wrong_bends":wrong,"tests":records,"passed_tests":sum(q["passed"] for q in records),"test_count":len(records)}

def align_chain_rolls(rig,height,front):
    """Choose a common hinge-plane normal for each two-bone chain."""
    planes={}
    for kind,side,up,low,end,target,pole,prop in LIMBS:
        a,b,c,chord,normal,length,p=chain_geometry(rig,up,low,front,kind,height)
        z=unit(chord.cross(normal));planes[up]=z;planes[low]=z
    bpy.context.view_layer.objects.active=rig;rig.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    for name,axis in planes.items():rig.data.edit_bones[name].align_roll(axis)
    bpy.ops.object.mode_set(mode="OBJECT")
