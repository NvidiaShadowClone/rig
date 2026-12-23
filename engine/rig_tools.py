"""Optional native Blender sidebar for pose-matched IK/FK changes."""
bl_info={"name":"VaultLabz Animation Controls","author":"VaultLabz","version":(0,7,0),"blender":(4,0,0),"location":"3D View > Sidebar > VaultLabz","category":"Animation"}
import bpy,math
from mathutils import Vector
LIMBS={
 "IK_arm_L":("upper_arm.L","forearm.L","hand.L","CTRL_hand_ik.L","CTRL_elbow_pole.L"),
 "IK_arm_R":("upper_arm.R","forearm.R","hand.R","CTRL_hand_ik.R","CTRL_elbow_pole.R"),
 "IK_leg_L":("thigh.L","shin.L","foot.L","CTRL_foot_ik.L","CTRL_knee_pole.L"),
 "IK_leg_R":("thigh.R","shin.R","foot.R","CTRL_foot_ik.R","CTRL_knee_pole.R")}

def update(rig):
    rig.update_tag();bpy.context.view_layer.update()

def angle(a,b):
    q=a.to_quaternion().rotation_difference(b.to_quaternion()).angle
    return min(q,2*math.pi-q)

def snap(rig,prop,mode):
    """Match a current pose; reject and restore incompatible FK configurations."""
    if prop not in LIMBS or prop not in rig:raise ValueError("Select a VaultLabz controlled limb")
    up,low,end,target,pole=LIMBS[prop]
    desired={n:rig.pose.bones[n].matrix.copy() for n in (up,low,end)}
    saved={p.name:p.matrix_basis.copy() for p in rig.pose.bones}
    old=float(rig[prop]);H=max(b.head_local.z for b in rig.data.bones if b.use_deform)-min(b.head_local.z for b in rig.data.bones if b.use_deform)
    try:
        if mode=="FK":
            rig[prop]=0.;update(rig)
            for n in (up,low,end):
                rig.pose.bones[n].matrix=desired[n];update(rig)
        elif mode=="IK":
            # Goal uses the current hand/foot pose. Derive the pole from the
            # current shoulder/elbow/wrist or hip/knee/ankle plane.
            a=rig.pose.bones[up].head.copy();b=rig.pose.bones[low].head.copy();c=rig.pose.bones[low].tail.copy()
            chord=(c-a).normalized()
            bend=b-a-chord*(b-a).dot(chord)
            pp=rig.pose.bones[pole]
            if bend.length<H*.00005:
                bend=pp.head-a-chord*(pp.head-a).dot(chord)
            if bend.length<1e-8:raise ValueError("Cannot determine the pole plane of this straight limb")
            dist=max((pp.head-b).length,H*.08)
            pmat=pp.matrix.copy();pmat.translation=b+bend.normalized()*dist
            rig.pose.bones[target].matrix=desired[end];pp.matrix=pmat;update(rig)
            rig[prop]=1.;update(rig)
        else:raise ValueError("Unknown switch mode")
        pos=max((rig.pose.bones[n].matrix.translation-desired[n].translation).length for n in desired)
        rot=max(angle(rig.pose.bones[n].matrix,desired[n]) for n in desired)
        if pos>H*.002 or rot>math.radians(4):raise ValueError("Current limb pose cannot be matched within IK/FK position and roll limits")
        return {"passed":True,"mode":mode,"position_delta":pos,"rotation_delta_degrees":math.degrees(rot)}
    except Exception:
        rig[prop]=old
        for n,m in saved.items():rig.pose.bones[n].matrix_basis=m
        update(rig);raise

class VLZ_OT_snap(bpy.types.Operator):
    bl_idname="vlz_anim.snap";bl_label="Match IK/FK";bl_options={"REGISTER","UNDO"}
    limb:bpy.props.EnumProperty(items=[(k,k.replace("IK_","").replace("_"," ").title(),"") for k in LIMBS])
    mode:bpy.props.EnumProperty(items=[("FK","Match FK",""),("IK","Match IK","")])
    def execute(self,context):
        try:
            r=snap(context.object,self.limb,self.mode)
            self.report({"INFO"},f"{self.mode} matched; rotation delta {r['rotation_delta_degrees']:.3f} degrees")
        except Exception as e:self.report({"ERROR"},str(e));return {"CANCELLED"}
        return {"FINISHED"}

class VLZ_PT_animation(bpy.types.Panel):
    bl_label="VaultLabz Animation"
    bl_idname="VLZ_PT_animation"
    bl_space_type="VIEW_3D";bl_region_type="UI";bl_category="VaultLabz"
    @classmethod
    def poll(cls,context):return context.object and context.object.type=="ARMATURE" and "vaultlabz_rig_version" in context.object
    def draw(self,context):
        layout=self.layout;rig=context.object
        for prop,names in LIMBS.items():
            row=layout.row(align=True);row.label(text=prop.replace("IK_","").replace("_"," ").title())
            row.prop(rig,f'["{prop}"]',text="IK",slider=True)
            row=layout.row(align=True)
            o=row.operator("vlz_anim.snap",text="Match FK");o.limb=prop;o.mode="FK"
            o=row.operator("vlz_anim.snap",text="Match IK");o.limb=prop;o.mode="IK"
        layout.label(text="Match before switching in a posed frame.")

def register():
    bpy.utils.register_class(VLZ_OT_snap);bpy.utils.register_class(VLZ_PT_animation)
def unregister():
    bpy.utils.unregister_class(VLZ_PT_animation);bpy.utils.unregister_class(VLZ_OT_snap)
if __name__=="__main__":
    register()
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type=="VIEW_3D":area.spaces.active.show_region_ui=True
