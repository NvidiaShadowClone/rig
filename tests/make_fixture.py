"""Generate original synthetic T/A pose test mesh. Blender 4.x."""
import bpy, math, sys
from pathlib import Path
from mathutils import Vector
bpy.ops.wm.read_factory_settings(use_empty=True)
args=sys.argv[sys.argv.index("--")+1:]
dest=Path(args[0]); mode=args[1] if len(args)>1 else "T"
parts=[]
def ellipsoid(name,c,r):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=24,ring_count=16,location=c)
    o=bpy.context.object;o.name=name;o.scale=r
    bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
    parts.append(o);return o
def limb(name,a,b,r):
    a=Vector(a);b=Vector(b);d=b-a
    o=ellipsoid(name,(a+b)/2,(r,r,d.length/2+r*.72))
    o.rotation_euler=d.to_track_quat('Z','Y').to_euler()
    return o
ellipsoid("pelvis",(0,0,.515),(.135,.085,.11))
ellipsoid("abdomen",(0,0,.635),(.118,.073,.16))
ellipsoid("chest",(0,0,.747),(.156,.095,.115))
ellipsoid("neck",(0,0,.842),(.048,.045,.085))
ellipsoid("head",(0,-.01,.925),(.067,.065,.09))
for i in (-1,1):
    ellipsoid("hip",(i*.085,0,.49),(.077,.075,.097))
    limb("thigh",(i*.083,0,.495),(i*.087,0,.286),.060)
    limb("shin",(i*.087,0,.286),(i*.087,.005,.075),.039)
    ellipsoid("foot",(i*.087,-.035,.035),(.045,.092,.036))
    shoulder=(i*.143,0,.779)
    elbow=(i*.306,0,.779 if mode in ("T","F") else .675)
    wrist=(i*.451,0,.779 if mode in ("T","F") else .575)
    limb("upperarm",shoulder,elbow,.045)
    limb("forearm",elbow,wrist,.035)
    if mode=="F":
        ellipsoid("palm",(i*.472,0,wrist[2]),(.044,.044,.017))
        for root_y,end_y,end_x,r in [(-.029,-.042,.553,.0095),(-.010,-.014,.574,.0102),(.010,.014,.570,.0096),(.029,.044,.545,.0085)]:
            limb("finger",(i*.49,root_y,wrist[2]),(i*end_x,end_y,wrist[2]),r)
        limb("thumb",(i*.454,-.025,wrist[2]),(i*.498,-.071,wrist[2]-.008),.0105)
    else:
        ellipsoid("palm",(i*.483,-.003,wrist[2]),(.055,.024,.032))
bpy.ops.object.select_all(action="DESELECT")
for o in parts:o.select_set(True)
bpy.context.view_layer.objects.active=parts[0]
bpy.ops.object.join(); o=bpy.context.object;o.name="FixtureBody"
# Unified surface; no loose intersections or primitive group boundaries.
o.data.remesh_voxel_size=.0038 if mode=="F" else .008
bpy.ops.object.voxel_remesh()
mod=o.modifiers.new("smooth","SMOOTH");mod.factor=.65;mod.iterations=3
bpy.ops.object.modifier_apply(modifier=mod.name)
bpy.ops.object.transform_apply(location=True,rotation=True,scale=True)
for p in o.data.polygons:p.use_smooth=True
mat=bpy.data.materials.new("Graphite");mat.diffuse_color=(.20,.32,.28,1);o.data.materials.append(mat)
dest.parent.mkdir(parents=True,exist_ok=True)
bpy.ops.export_scene.gltf(filepath=str(dest),export_format="GLB")
