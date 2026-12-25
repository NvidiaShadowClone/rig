"""PLY, USD, VRM and BLEND readers for import_model. Sources are only ever read."""
import bpy
from pathlib import Path
from mathutils import Matrix
from fit import FitError
from formats import problem,unreadable,unsupported

def call(op,**options):
    # Importer options differ between Blender versions, so drop unknown ones.
    known=op.get_rna_type().properties.keys()
    if "CANCELLED" in op(**{k:v for k,v in options.items() if k in known}):raise RuntimeError("the importer stopped")

def usd(path):
    op=bpy.ops.wm.usd_import
    scale=1.
    # Blender 4.3 ignores metersPerUnit; later versions convert it themselves.
    if "apply_unit_conversion_scale" not in op.get_rna_type().properties.keys():
        try:from pxr import Usd,UsdGeom
        except ImportError:print("AUTORIG | USD units unavailable; reading the file as metres",flush=True)
        else:scale=UsdGeom.GetStageMetersPerUnit(Usd.Stage.Open(str(path)))
    call(op,filepath=str(path),scale=scale,apply_unit_conversion_scale=True,set_frame_range=False,
        import_cameras=False,import_curves=False,import_lights=False,import_volumes=False,import_points=False,
        import_skeletons=True,import_blendshapes=True,support_scene_instancing=False,
        import_textures_mode="IMPORT_PACK",validate_meshes=True,create_world_material=False)

def blend(path):
    """Append the visible meshes of the active scene to an empty session, so nothing else in the file comes along."""
    bpy.ops.wm.open_mainfile(filepath=str(path),load_ui=False,use_scripts=False)
    layer=bpy.context.view_layer;layer.update()
    seen=[o for o in bpy.context.scene.objects if o.visible_get(view_layer=layer)]
    meshes=[o for o in seen if o.type=="MESH" and len(o.data.vertices)]
    if any(o.type=="ARMATURE" for o in seen) or any(o.find_armature() for o in meshes):
        raise FitError("This BLEND file has a skeleton. Export the character from Blender as FBX or GLB to keep its rig, or remove the armature to make a new one")
    if not meshes:raise FitError("This BLEND file has no visible mesh in its active scene")
    if any(o.library or o.data.library for o in meshes):
        raise FitError("This BLEND file links meshes from another file. Make them local in Blender and save a copy")
    if any(o.modifiers or o.data.shape_keys for o in meshes):
        raise FitError("This BLEND file has modifiers or shape keys on a visible mesh. Apply them in Blender and save a copy")
    placed={o.name:o.matrix_world.copy() for o in meshes}
    images={i.name:bpy.path.abspath(i.filepath) for i in bpy.data.images if not i.library and i.filepath.startswith("//")}
    bpy.ops.wm.read_factory_settings(use_empty=True)
    names=list(placed)
    with bpy.data.libraries.load(str(path),link=False) as (_,wanted):wanted.objects=list(names)
    objects=list(wanted.objects)
    if len(objects)!=len(names) or any(o is None for o in objects):raise RuntimeError("a mesh could not be loaded")
    for name,o in zip(names,objects):
        bpy.context.scene.collection.objects.link(o)
        o.parent=None;o.constraints.clear();o.animation_data_clear()
        o.hide_viewport=o.hide_render=False
        o.delta_location=o.delta_rotation_euler=(0,0,0);o.delta_rotation_quaternion=(1,0,0,0);o.delta_scale=(1,1,1)
        # Bake here: an object transform cannot hold the shear a scaled parent may add.
        if o.data.users>1:o.data=o.data.copy()
        o.data.transform(placed[name])
        if placed[name].determinant()<0:o.data.flip_normals()
        o.matrix_world=Matrix.Identity(4)
    for o in list(bpy.data.objects):
        if o not in objects:bpy.data.objects.remove(o,do_unlink=True)
    for i in bpy.data.images:
        if i.name in images:i.filepath=images[i.name]
    bpy.context.view_layer.update()

READERS={".ply":lambda p:call(bpy.ops.wm.ply_import,filepath=str(p)),
         ".vrm":lambda p:call(bpy.ops.import_scene.gltf,filepath=str(p)),
         ".blend":blend,**dict.fromkeys((".usd",".usda",".usdc",".usdz"),usd)}

def load(path):
    path=Path(path);reader=READERS.get(path.suffix.lower())
    if not reader:raise FitError(unsupported(path))
    found=problem(path)
    if found:raise FitError(found)
    try:reader(path)
    except FitError:raise
    except Exception as exc:raise FitError(unreadable(path,exc)) from exc
