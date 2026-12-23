"""Create an original close-fitting partial torso layer from a fixture."""
import bpy,sys
from pathlib import Path
bpy.ops.wm.read_factory_settings(use_empty=True)
src,dst=sys.argv[sys.argv.index("--")+1:]
bpy.ops.import_scene.gltf(filepath=src)
body=next(o for o in bpy.context.scene.objects if o.type=="MESH")
body.data.update()
faces=[list(p.vertices) for p in body.data.polygons if .58<p.center.z<.74 and abs(p.center.x)<.10]
# Fixture is baked; make a separate offset patch with original topology.
if not faces:raise RuntimeError("No torso patch detected")
ids=sorted(set(i for f in faces for i in f)); mapping={i:j for j,i in enumerate(ids)}
verts=[body.data.vertices[i].co+body.data.vertices[i].normal*.007 for i in ids]
mesh=bpy.data.meshes.new("Layer");mesh.from_pydata(verts,[],[[mapping[i] for i in f] for f in faces]);mesh.update()
layer=bpy.data.objects.new("TorsoLayer",mesh);bpy.context.collection.objects.link(layer)
layer.matrix_world=body.matrix_world.copy()
bpy.ops.export_scene.gltf(filepath=dst,export_format="GLB")
