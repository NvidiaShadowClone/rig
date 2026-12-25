"""PLY, USD, VRM and BLEND readers for import_model. Sources are only ever read.
A reader may return a list of warnings for the report."""
import bpy
from pathlib import Path
from mathutils import Matrix
from fit import FitError
import formats

def call(op,**options):
    # Importer options differ between Blender versions, so drop unknown ones.
    known=op.get_rna_type().properties.keys()
    if "CANCELLED" in op(**{k:v for k,v in options.items() if k in known}):raise RuntimeError("the importer stopped")

def usd(path):
    op=bpy.ops.wm.usd_import
    # Newer Blender versions only expose the bundled USD module on request.
    if hasattr(bpy.utils,"expose_bundled_modules"):bpy.utils.expose_bundled_modules()
    # A guess would give a wrong size or speed that no later check can notice.
    try:from pxr import Usd,UsdGeom
    except ImportError as exc:raise FitError(formats.USD_UNREADABLE) from exc
    stage=Usd.Stage.Open(str(path))
    rate=stage.GetTimeCodesPerSecond()
    # Blender 4.3 ignores metersPerUnit; later versions convert it themselves.
    known="apply_unit_conversion_scale" in op.get_rna_type().properties.keys()
    scale=1. if known else UsdGeom.GetStageMetersPerUnit(stage)
    del stage
    call(op,filepath=str(path),scale=scale,apply_unit_conversion_scale=True,set_frame_range=False,
        import_cameras=False,import_curves=False,import_lights=False,import_volumes=False,import_points=False,
        import_skeletons=True,import_blendshapes=True,support_scene_instancing=False,
        import_textures_mode="IMPORT_PACK",validate_meshes=True,create_world_material=False)
    # Keys are placed on raw time codes, so the scene must run at the stage's rate.
    if rate>0 and any(o.type=="ARMATURE" for o in bpy.context.scene.objects):
        render=bpy.context.scene.render
        render.fps,render.fps_base=formats.frame_rate(rate)

def blend(path):
    """Append the visible meshes of the active scene to an empty session, so nothing else in the file comes along."""
    bpy.ops.wm.open_mainfile(filepath=str(path),load_ui=False,use_scripts=False)
    layer=bpy.context.view_layer;layer.update()
    seen=[o for o in bpy.context.scene.objects if o.visible_get(view_layer=layer)]
    meshes=[o for o in seen if o.type=="MESH" and len(o.data.vertices)]
    if any(o.type=="ARMATURE" for o in seen) or any(o.find_armature() for o in meshes):
        raise FitError(formats.BLEND_SKELETON)
    warnings=formats.ignored(seen)
    if not meshes:raise FitError(formats.BLEND_NOT_MESH if warnings else formats.BLEND_EMPTY)
    if any(o.library or o.data.library for o in meshes):
        raise FitError(formats.BLEND_LINKED)
    if any(o.modifiers or o.data.shape_keys for o in meshes):
        raise FitError(formats.BLEND_MODIFIED)
    # The empty session uses metres, so apply the file's own unit scale.
    units=bpy.context.scene.unit_settings
    metres=Matrix.Scale(1. if units.system=="NONE" else units.scale_length,4)
    placed={o.name:metres@o.matrix_world for o in meshes}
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
    return warnings

READERS={".ply":lambda p:call(bpy.ops.wm.ply_import,filepath=str(p)),
         ".vrm":lambda p:call(bpy.ops.import_scene.gltf,filepath=str(p)),
         ".blend":blend,**dict.fromkeys((".usd",".usda",".usdc",".usdz"),usd)}

def load(path):
    path=Path(path);reader=READERS.get(path.suffix.lower())
    if not reader:raise FitError(formats.unsupported(path))
    found=formats.problem(path)
    if found:raise FitError(found)
    try:return formats.notes(path)+(reader(path) or [])
    except FitError:raise
    except Exception as exc:raise FitError(formats.unreadable(path,exc)) from exc
