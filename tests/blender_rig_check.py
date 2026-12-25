"""Check rig_check.py against files written by Blender's own glTF exporter.
Run: blender --background --python-exit-code 1 --python tests/blender_rig_check.py"""
import sys, tempfile
from pathlib import Path
import bpy

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rig_check


def export(path, copy_weight):
    """Two quads that touch at z=1, on two bones. The upper quad's copy of the shared edge gets `copy_weight` on 'lower'."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    data = bpy.data.armatures.new("Rig"); rig = bpy.data.objects.new("Rig", data)
    bpy.context.scene.collection.objects.link(rig)
    bpy.context.view_layer.objects.active = rig; rig.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    lower = data.edit_bones.new("lower"); lower.head, lower.tail = (0, 0, 0), (0, 0, 1)
    upper = data.edit_bones.new("upper"); upper.head, upper.tail = (0, 0, 1), (0, .3, 2)
    upper.parent = lower
    bpy.ops.object.mode_set(mode="OBJECT")
    mesh = bpy.data.meshes.new("Body")
    mesh.from_pydata([(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1), (0, 0, 1), (1, 0, 1), (1, 0, 2), (0, 0, 2)], [], [(0, 1, 2, 3), (4, 5, 6, 7)])
    body = bpy.data.objects.new("Body", mesh); bpy.context.scene.collection.objects.link(body)
    body.parent = rig; body.modifiers.new("Armature", "ARMATURE").object = rig
    groups = body.vertex_groups.new(name="lower"), body.vertex_groups.new(name="upper")
    for i, w in enumerate((1, 1, .5, .5, copy_weight, copy_weight, 0, 0)):
        for group, value in zip(groups, (w, 1 - w)):
            if value:
                group.add([i], value, "REPLACE")
    rig.location, rig.scale = (3, 0, 0), (.5, .5, .5)
    bpy.context.view_layer.update()
    bpy.ops.export_scene.gltf(filepath=str(path), export_format="GLB", export_animations=False)


with tempfile.TemporaryDirectory() as folder:
    path = Path(folder) / "rig.glb"
    export(path, .5)
    report = rig_check.check_file(path)
    if report["exit_code"] or any(f["level"] != "note" for f in report["findings"]) or report["joints"] != 2 or report["skinned_vertices"] < 6:
        raise RuntimeError(f"A correct Blender export was not called clean: {report}")
    print("OK clean Blender export, bind matrices match the nodes")
    export(path, .9)
    report = rig_check.check_file(path)
    seams = [f for f in report["findings"] if f["code"] == "seam-weights"]
    if report["exit_code"] != 1 or len(seams) != 1 or seams[0]["count"] != 2:
        raise RuntimeError(f"Different weights at two shared points were not found: {report}")
    print("OK seam copies with different weights are found")
print("RIG CHECK BLENDER TEST PASSED")
