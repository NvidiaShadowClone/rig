"""Height and ground placement through the real pipeline.

blender --background --python-exit-code 1 --python tests/blender_real_height.py
"""
import json, sys, tempfile
from pathlib import Path
from unittest.mock import patch
import bpy
import numpy as np
from mathutils import Matrix
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine"))
import markers, placement, worker

SOURCE = ROOT / "examples" / "mannequin_T.glb"


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (" | " + str(detail) if detail else ""), flush=True)
    if not ok:
        raise AssertionError(name + " " + str(detail))


def near(a, b, tolerance):
    return bool(np.allclose(np.asarray(a, float), np.asarray(b, float), rtol=0, atol=tolerance))


def save_moved(path, scale, offset, shoes=False):
    """Export the mannequin at another size and position, optionally with a lower separate mesh."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(SOURCE))
    move = Matrix.Translation(offset) @ Matrix.Scale(scale, 4)
    for o in [o for o in bpy.context.scene.objects if o.type == "MESH"]:
        world = o.matrix_world.copy()
        o.parent = None
        o.data.transform(move @ world)
        o.matrix_world = Matrix.Identity(4)
    if shoes:
        v = np.array([p.co for p in o.data.vertices])
        low = v[:, 2].min()
        foot = v[(v[:, 2] < low + .02 * scale) & (v[:, 0] > offset[0])].mean(0)
        r, h = .03 * scale, .01 * scale
        points = [(foot[0] + x * r, foot[1] + y * r, low + z * h) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
        mesh = bpy.data.meshes.new("Shoe")
        mesh.from_pydata(points, [], [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)])
        bpy.context.collection.objects.link(bpy.data.objects.new("Shoe", mesh))
    bpy.ops.export_scene.gltf(filepath=str(path), export_format="GLB")


def rig(source, output, *extra):
    argv = ["blender", "--", "--input", str(source), "--output", str(output), "--formats", "glb",
            "--hands", "body", "--collision", "off", "--rig", "deform", *extra]
    with patch.object(sys, "argv", argv):
        try:
            worker.main()
        except SystemExit:
            pass
    return json.loads((output / "report.json").read_text(encoding="utf-8"))


def exported(path):
    """World vertices of each exported mesh, and the bone heads."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(path))
    bpy.context.view_layer.update()
    arm = next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")
    shapes = {b.custom_shape for b in arm.pose.bones}
    meshes = [np.array([o.matrix_world @ v.co for v in o.data.vertices]) for o in bpy.context.scene.objects
              if o.type == "MESH" and o not in shapes]
    return sorted(meshes, key=len, reverse=True), {b.name: np.array(arm.matrix_world @ b.head_local) for b in arm.data.bones}


def main(folder):
    # A 1 cm character, away from the origin, with markers and a separate lower mesh.
    tiny, scale, offset = folder / "tiny.glb", .01, (.03, -.02, .05)
    save_moved(tiny, scale, offset, shoes=True)
    doc = json.loads((ROOT / "examples/markers/mannequin_T.adjusted.json").read_text(encoding="utf-8"))
    points = {k: np.array(p) * scale + offset for k, p in doc["landmarks"].items()}
    marker_file = markers.save(folder / "tiny.json", tiny, points, doc["rotation_matrix"])
    report = rig(tiny, folder / "tiny", "--height", "1.8", "--ground", "--markers", str(marker_file))
    check("tiny character is accepted", report["status"] == "PASS", report.get("error"))
    place = report["placement"]
    check("original size is reported", near(place["measured"]["height"], .01, .002), place["measured"])
    check("a chosen height gives no size warning", not any("metres tall" in w for w in report["warnings"]))
    meshes, heads = exported(folder / "tiny" / "character.glb")
    check("both meshes are exported", len(meshes) == 2, len(meshes))
    got = placement.measure(meshes[0], meshes)
    check("exported body is 1.8 m tall", near(got["height"], 1.8, 1e-4), got["height"])
    check("lowest mesh touches the ground", near(got["lowest_point"], 0, 1e-4), got["lowest_point"])
    check("body is centred", near(got["center_offset"], 0, 1e-4), got["center_offset"])
    check("the separate mesh stays below the body", near(meshes[0][:, 2].min(), .01 * scale * place["scale"], 1e-4), meshes[0][:, 2].min())
    moved = placement.apply(np.array(place["imported_to_output"]), points["elbow.L"])
    check("bones follow the markers", near(heads["forearm.L"], moved, 1e-3), heads["forearm.L"])

    # The exported character now has a skeleton, so placement must be refused.
    for option in (("--height", "1.8"), ("--ground",)):
        report = rig(folder / "tiny" / "character.glb", folder / ("rigged" + option[0]), *option)
        check("rigged input is refused with " + option[0], report["status"] == "FAIL" and "already has a skeleton" in report["error"], report.get("error"))

    # A 100 m character keeps its size unless asked.
    big, offset = folder / "big.glb", (30., -20., 45.)
    save_moved(big, 100., offset)
    report = rig(big, folder / "big")
    check("large character is accepted", report["status"] == "PASS", report.get("error"))
    check("placement is only reported", not report["placement"]["applied"] and "matrix" not in report["placement"])
    check("unusual size is mentioned", any("metres tall" in w for w in report["warnings"]))
    meshes, _ = exported(folder / "big" / "character.glb")
    got, want = placement.measure(meshes[0]), report["placement"]["measured"]
    check("size and position are left alone", all(near(got[k], want[k], .01) for k in want), got)
    check("measured offset is the real one", near(want["center"], offset[:2], 5.), want)

    # A model lying on its side is stood up first, then measured and placed.
    report = rig(ROOT / "tests/fixtures/mannequin_rotated.glb", folder / "turned", "--height", "1.8", "--ground")
    check("rotated character is accepted", report["status"] == "PASS" and report["orientation"]["rotated"], report.get("error"))
    got = placement.measure(exported(folder / "turned" / "character.glb")[0][0])
    check("rotated character is 1.8 m, grounded and centred",
          near([got["height"], got["lowest_point"], got["center_offset"]], [1.8, 0, 0], 1e-4), got)

    report = rig(SOURCE, folder / "bad", "--height", "nan")
    check("a height that is not a number is rejected", report["status"] == "FAIL" and "Height must be" in report["error"], report.get("error"))


with tempfile.TemporaryDirectory() as d:
    main(Path(d))
print("All height and ground checks passed")
