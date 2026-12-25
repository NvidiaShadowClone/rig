"""Blender side of the optional twist bones: edit bones and the constraints that turn them."""
import math
import bpy
from mathutils import Vector
from twist import DRIVEN, extend

CONSTRAINT="VaultLabz Twist"

def add_twist_bones(rig,bones):
    result=extend(bones)
    bpy.ops.object.select_all(action="DESELECT")
    rig.select_set(True);bpy.context.view_layer.objects.active=rig
    bpy.ops.object.mode_set(mode="EDIT")
    eb=rig.data.edit_bones
    for b in result[len(bones):]:
        n=eb.new(b.name);n.head=Vector(b.head);n.tail=Vector(b.tail)
        # Same direction and roll as the limb, so both share their local axes.
        n.roll=eb[b.parent].roll
        n.parent=eb[b.parent];n.use_connect=False
    bpy.ops.object.mode_set(mode="OBJECT")
    return result

def add_twist_constraints(rig):
    """Swing-twist reading of the source along the limb, so bending adds no false turn.

    LOCAL_OWNER_ORIENT expresses the source in the leaf's rest axes. The foot needs it
    because its own Y axis points forward, not along the shin.
    """
    made=[]
    for leaf,limb,source,factor in DRIVEN:
        if leaf not in rig.pose.bones:continue
        c=rig.pose.bones[leaf].constraints.new("TRANSFORM");c.name=CONSTRAINT
        c.target=rig;c.subtarget=source
        c.target_space="LOCAL_OWNER_ORIENT";c.owner_space="LOCAL"
        c.map_from="ROTATION";c.map_to="ROTATION"
        c.from_rotation_mode="SWING_TWIST_Y";c.to_euler_order="XYZ"
        c.map_to_x_from="X";c.map_to_y_from="Y";c.map_to_z_from="Z"
        c.from_min_y_rot=-math.pi;c.from_max_y_rot=math.pi
        c.to_min_y_rot=-math.pi*factor;c.to_max_y_rot=math.pi*factor
        c.mix_mode_rot="REPLACE"
        made.append({"bone":leaf,"parent":limb,"source":source,"factor":factor})
    bpy.context.view_layer.update()
    return made
