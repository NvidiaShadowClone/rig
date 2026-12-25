"""Exercise the version-dependent Blender calls. Works in Blender 4.3 and later.

blender --background --python-exit-code 1 --python tests/blender_compat.py
"""
import argparse, json, math, sys, tempfile, time
from pathlib import Path
from unittest.mock import patch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine"))
import bpy
import numpy as np
from mathutils import Matrix, Vector
import compat, game, marker_editor, preview, worker
from controls import LIMBS, move_control, reset, set_switch
from fit import Bone
from rig_tools import snap

FORMATS = ["blend", "fbx", "glb"]
STARTED = time.monotonic()


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} | {time.monotonic() - STARTED:5.1f}s | {name} {detail}", flush=True)
    if not ok:
        raise AssertionError(name)


def job(source, output):
    output.mkdir()
    args = argparse.Namespace(input=source, output=output, formats=list(FORMATS), method="auto", validation="strict",
                              hands="auto", orientation="auto", collision="strict", markers=None, rig="controls")
    report = {"warnings": []}
    worker.run(args, report)
    json.dumps(report, allow_nan=False)
    return report


def arguments():
    """Every named operator argument used by the engine must still exist."""
    ops = bpy.ops
    for op, names in (
            (ops.import_scene.gltf, "filepath"),
            (ops.wm.obj_import, "filepath"),
            (ops.wm.stl_import, "filepath"),
            (ops.export_scene.fbx, "filepath use_selection add_leaf_bones bake_anim path_mode embed_textures object_types "
                                   "bake_anim_use_all_actions bake_anim_use_nla_strips bake_anim_simplify_factor"),
            (ops.export_scene.gltf, "filepath export_format use_selection export_animations export_all_influences "
                                    "export_frame_range export_animation_mode"),
            (ops.wm.read_factory_settings, "use_empty"),
            (ops.wm.read_homefile, "filepath load_ui use_splash"),
            (ops.wm.open_mainfile, "filepath load_ui"),
            (ops.wm.save_as_mainfile, "filepath copy"),
            (ops.object.parent_set, "type"),
            (ops.object.select_all, "action"),
            (ops.pose.select_all, "action"),
            (ops.object.mode_set, "mode")):
        rna = op.get_rna_type()
        missing = set(names.split()) - set(rna.properties.keys())
        check("arguments of " + rna.identifier, not missing, str(sorted(missing) or ""))
    legacy, native = bpy.ops.import_scene.fbx, bpy.ops.wm.fbx_import
    check("missing operator is detected", not compat.has_operator(bpy.ops.wm.autorig_no_such_operator))
    check("an FBX importer exists", compat.has_operator(legacy) or compat.has_operator(native),
          f"legacy={compat.has_operator(legacy)} native={compat.has_operator(native)}")


def arrays():
    matrix = Matrix.Translation((.1, -.2, .3)) @ Matrix.Rotation(.4, 4, "X")
    a = compat.to_array(matrix)
    check("matrix to float64", a.dtype == np.float64 and a.shape == (4, 4)
          and all(a[i, j] == matrix[i][j] for i in range(4) for j in range(4)))
    v = Vector((.1, .2, .3))
    b = compat.to_array(v)
    check("vector to float64", b.dtype == np.float64 and b.tolist() == list(v))


def mesh_imports(folder):
    points = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
    faces = [(0, 2, 1), (0, 1, 3), (1, 2, 3), (0, 3, 2)]
    obj = folder / "tetra.obj"
    obj.write_text("".join("v %g %g %g\n" % p for p in points) + "".join("f %d %d %d\n" % tuple(i + 1 for i in f) for f in faces))
    stl = folder / "tetra.stl"
    stl.write_text("solid t\n" + "".join("facet normal 0 0 0\nouter loop\n" + "".join("vertex %g %g %g\n" % points[i] for i in f)
                                        + "endloop\nendfacet\n" for f in faces) + "endsolid t\n")
    for path in (obj, stl):
        meshes = worker.import_model(path)
        check("import " + path.suffix, len(meshes) == 1 and len(meshes[0].data.vertices) >= 4)
    ascii_fbx = folder / "ascii.fbx"
    flat = ",".join("%g" % x for p in points for x in p)
    index = ",".join("%d,%d,%d" % (a, b, -c - 1) for a, b, c in faces)
    ascii_fbx.write_text(f"""; FBX 7.4.0 project file
FBXHeaderExtension:  {{
	FBXHeaderVersion: 1003
	FBXVersion: 7400
}}
Objects:  {{
	Geometry: 100, "Geometry::Tetra", "Mesh" {{
		Vertices: *12 {{
			a: {flat}
		}}
		PolygonVertexIndex: *12 {{
			a: {index}
		}}
		GeometryVersion: 124
	}}
	Model: 200, "Model::Tetra", "Mesh" {{
		Version: 232
	}}
}}
Connections:  {{
	C: "OO",200,0
	C: "OO",100,200
}}
""")
    if compat.has_operator(bpy.ops.wm.fbx_import):
        meshes = worker.import_model(ascii_fbx)
        check("ASCII FBX through the newer importer", len(meshes) == 1 and len(meshes[0].data.vertices) == 4)
    else:
        try:
            worker.import_model(ascii_fbx)
            refused = False
        except RuntimeError:
            refused = True
        check("ASCII FBX is still refused without the newer importer", refused)


def animated_source(path):
    """A two-bone tube that bends over eleven frames."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    rings, sides = 9, 12
    points = [(.1 * math.cos(math.tau * k / sides), .1 * math.sin(math.tau * k / sides), r / (rings - 1))
              for r in range(rings) for k in range(sides)]
    faces = [(r * sides + k, r * sides + (k + 1) % sides, (r + 1) * sides + (k + 1) % sides, (r + 1) * sides + k)
             for r in range(rings - 1) for k in range(sides)]
    mesh = bpy.data.meshes.new("Tube")
    mesh.from_pydata(points, [], faces)
    mesh.update()
    tube = bpy.data.objects.new("Tube", mesh)
    bpy.context.collection.objects.link(tube)
    bones = [Bone("low", np.array([0., 0, 0]), np.array([0., 0, .5]), None, ""),
             Bone("high", np.array([0., 0, .5]), np.array([0., 0, 1]), "low", "")]
    rig = worker.create_rig(bones)
    upper = np.clip((np.array(points)[:, 2] - .4) / .2, 0, 1)
    worker.bind(tube, rig, bones, np.stack([1 - upper, upper], axis=1))
    scene = bpy.context.scene
    scene.frame_start, scene.frame_end = 1, 11
    bone = rig.pose.bones["high"]
    bone.rotation_mode = "XYZ"
    for frame, angle in ((1, 0), (11, 60)):
        bone.rotation_euler = (math.radians(angle), 0, 0)
        bone.keyframe_insert(data_path="rotation_euler", frame=frame)
    bpy.ops.export_scene.fbx(filepath=str(path), add_leaf_bones=False, bake_anim=True,
                             bake_anim_use_all_actions=False, bake_anim_use_nla_strips=False)


def animation(folder):
    from preserve import inspect_scene
    source = folder / "tube.fbx"
    animated_source(source)
    check("animated FBX has a skeleton", worker.import_model(source) is None)
    samples = inspect_scene()[3]
    moved = float(np.abs(samples[0] - samples[-1]).max())
    size = float(np.ptp(samples[0], axis=0).max())
    check("imported action drives the mesh", moved > .2 * size, f"{moved / size:.3f} of its size")
    report = job(source, folder / "tube")
    check("existing animation survives every format", report["status"] == "PASS" and len(report["export_verification"]) == 3)


def character(folder):
    report = job(ROOT / "examples" / "mannequin_T.glb", folder / "hero")
    check("full rig job", report["status"] == "PASS" and len(report["export_verification"]) == 3, report["selected_method"])
    print("INFO | heat binding:", [w for w in report["warnings"] if "Heat" in w] or "no warning", "| candidates:", sorted(report["candidates"]), flush=True)
    check("IK/FK controls", report["control_validation"]["passed"])
    blend = folder / "hero" / "character.blend"

    bpy.ops.wm.open_mainfile(filepath=str(blend), load_ui=False)
    rig = next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")
    check("bone collections and colours", set(rig.data.collections.keys()) == {"Deform / FK", "Animation Controls"}
          and rig.data.bones["CTRL_hand_ik.L"].color.palette == "THEME03"
          and rig.pose.bones["CTRL_hand_ik.L"].custom_shape is not None)
    kind, side, upper, lower, end, target, pole, prop = LIMBS[0]
    for value in (0., .5, 1.):
        set_switch(rig, prop, value)
        actual = rig.evaluated_get(bpy.context.evaluated_depsgraph_get()).pose.bones[lower].constraints["VaultLabz Two-Bone IK"].influence
        check(f"driver at {value}", abs(actual - value) < 1e-4, f"{actual:.5f}")
    reset(rig)
    move_control(rig, target, -.13 * (rig.data.bones[lower].tail_local - rig.data.bones[upper].head_local))
    check("pose-matched IK/FK switch", all(snap(rig, prop, mode)["passed"] for mode in ("FK", "IK")))

    preview.start(str(blend), "Walk")
    scene = bpy.context.scene
    rig = next(o for o in scene.objects if o.type == "ARMATURE")
    heights = []
    for frame in (1, 9):
        scene.frame_set(frame)
        heights.append((rig.matrix_world @ rig.pose.bones["pelvis"].head).z)
    check("preview keyframes play", abs(heights[0] - heights[1]) > 1e-3, f"{heights[0]:.4f} {heights[1]:.4f}")
    preview.start(str(blend), "Weights")
    check("weight inspection mode", bpy.context.mode == "PAINT_WEIGHT", bpy.context.mode)

    unity = folder / "unity.fbx"
    game.convert(folder / "hero" / "character.glb", "Unity", unity)
    check("game conversion", unity.stat().st_size > 0)


def markers(folder):
    saved = folder / "markers.json"
    argv = ["blender", "--", "--input", str(ROOT / "examples" / "mannequin_T.glb"), "--output", str(saved), "--headless-save"]
    with patch.object(sys, "argv", argv):
        marker_editor.main()
    check("marker editor registers and saves", len(json.loads(saved.read_text(encoding="utf-8"))["landmarks"]) == len(marker_editor.LANDMARKS))


print("Blender", bpy.app.version_string, "| Python", sys.version.split()[0], "| NumPy", np.__version__, flush=True)
note = compat.version_note(bpy.app.version, bpy.app.version_string)
check("version note", (note is None) == (bpy.app.version[:2] == compat.TESTED_BLENDER), note or "")
with tempfile.TemporaryDirectory() as d:
    folder = Path(d)
    arguments()
    arrays()
    mesh_imports(folder)
    animation(folder)
    character(folder)
    markers(folder)
print("BLENDER_COMPAT PASS", flush=True)
