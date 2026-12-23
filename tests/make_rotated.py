import bpy,sys
from pathlib import Path
from mathutils import Matrix
bpy.ops.wm.read_factory_settings(use_empty=True)
args=sys.argv[sys.argv.index("--")+1:]
src,dst=args[:2]
axis=args[2] if len(args)>2 else "X"
angle=float(args[3]) if len(args)>3 else 90.
import math
bpy.ops.import_scene.gltf(filepath=src)
for o in bpy.context.scene.objects:
    if o.type=="MESH":o.data.transform(Matrix.Rotation(math.radians(angle),4,axis));o.data.update()
bpy.ops.export_scene.gltf(filepath=dst,export_format="GLB")
