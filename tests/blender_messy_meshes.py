"""Floating specks through the real pipeline.
blender --background --python-exit-code 1 --python tests/blender_messy_meshes.py
"""
import json, sys, tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "engine")]
import bpy
import numpy as np
from mathutils import Quaternion
import worker
from autorig import run_job
from floating import FLAG, set_aside


def check(ok, name, detail=""):
    print(("ok   " if ok else "FAIL ") + name, detail, flush=True)
    if not ok:
        raise AssertionError(f"{name} {detail}")


def speck(centre, size):
    v = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]) * size + centre
    f = [(0, 2, 4), (2, 1, 4), (1, 3, 4), (3, 0, 4), (2, 0, 5), (1, 2, 5), (3, 1, 5), (0, 3, 5)]
    return v, f


def add_specks(name, centres, size):
    v, f = [], []
    for c in centres:
        pv, pf = speck(c, size)
        f += [tuple(i + 6 * len(v) for i in face) for face in pf]
        v.append(pv)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(np.concatenate(v).tolist(), [], f)
    o = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(o)
    return o


def messy_scene(source):
    """The example with 20 specks inside the body mesh and 10 in a mesh of their own."""
    meshes = worker.import_model(source)
    body = meshes[0]
    v = worker.read_mesh(body)[0]
    H = float(np.ptp(v, axis=0).max())
    rng = np.random.default_rng(3)
    away = rng.normal(size=(30, 3))
    away /= np.linalg.norm(away, axis=1)[:, None]
    centres = (v.min(0) + v.max(0)) / 2 + away * H * rng.uniform(1.5, 4, (30, 1))
    inner = add_specks("inner", centres[:20], H * .003)
    outer = add_specks("Loose specks", centres[20:], H * .003)
    bpy.ops.object.select_all(action="DESELECT")
    inner.select_set(True)
    body.select_set(True)
    bpy.context.view_layer.objects.active = body
    bpy.ops.object.join()
    return body, outer, v, H


def corner_normals(o, count):
    a = np.empty(len(o.data.loops) * 3, np.float32)
    o.data.corner_normals.foreach_get("vector", a)
    return a.reshape(-1, 3)[:count]


def job(source, folder, formats, rig):
    dest, data = run_job(bpy.app.binary_path, source, folder, formats, emit=lambda s: None, rig=rig)
    return dest, data


T = ROOT / "examples" / "mannequin_T.glb"
with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    # Clean models are not touched at all.
    meshes = worker.import_model(ROOT / "examples" / "mannequin_layer.glb")
    kept, specks, summary = set_aside(meshes, worker.read_mesh)
    check(kept is meshes and not specks and summary is None, "clean model is left alone")

    # Splitting keeps the body, its UVs and its normals.
    body, outer, v, H = messy_scene(T)
    before = corner_normals(body, None)
    uvs = len(body.data.uv_layers)
    kept, specks, summary = set_aside([body, outer], worker.read_mesh)
    after = corner_normals(body, None)
    check(kept == [body] and len(specks) == 2, "specks moved out of the body", str([o.name for o in specks]))
    check(summary["ignored"] == 30 and summary["vertices"] == 180, "specks counted", str(summary))
    check(np.array_equal(worker.read_mesh(body)[0], v), "body vertices are unchanged")
    check(np.abs(after - before[:len(after)]).max() < 1e-3, "body normals are unchanged")
    check(len(body.data.uv_layers) == uvs, "UV layers are kept")

    # A rotated model takes its specks along.
    body, outer, v, H = messy_scene(ROOT / "tests" / "fixtures" / "mannequin_rotated.glb")
    kept, specks, _ = set_aside([body, outer], worker.read_mesh)
    chosen, data = worker.select_body(kept)
    data.update(specks)
    gap = {o: np.linalg.norm(d[0][0] - data[body][0][0]) for o, d in specks.items()}
    report = {}
    worker.orient_and_fit(body, data, report, "auto", "body")
    check(report["orientation"]["rotated"], "rotated fixture was normalised")
    for o in specks:
        moved = np.linalg.norm(worker.read_mesh(o)[0][0] - worker.read_mesh(body)[0][0])
        check(abs(moved - gap[o]) < 1e-3 * H, "specks turn with the body", o.name)

    # Full jobs: the same skeleton with and without specks.
    messy_scene(T)
    source = tmp / "messy.glb"
    bpy.ops.export_scene.gltf(filepath=str(source), export_format="GLB")
    _, clean = job(T, tmp / "clean", ["glb"], "deform")
    check(clean["status"] == "PASS" and "floating_parts" not in clean, "clean job passes without a speck note", clean.get("error", ""))
    dest, messy = job(source, tmp / "messy", ["blend", "fbx", "glb"], "controls")
    check(messy["status"] == "PASS", "messy job passes", messy.get("error", ""))
    check(messy["floating_parts"]["ignored"] == 30, "report counts the specks")
    H = clean["fit"]["height"]
    check([b["name"] for b in clean["skeleton"]] == [b["name"] for b in messy["skeleton"]], "same bones")
    shift = max(np.abs(np.subtract(a[k], b[k])).max() for a, b in zip(clean["skeleton"], messy["skeleton"]) for k in ("head", "tail"))
    check(shift < .01 * H, "same joints", f"{shift / H:.5f} of the height")

    # Specks are still in the saved file, each held by one bone, and do not stretch.
    bpy.ops.wm.open_mainfile(filepath=str(dest / "character.blend"), load_ui=False)
    held = [o for o in bpy.data.objects if o.type == "MESH" and o.get(FLAG)]
    check(len(held) == 2, "speck objects are in the BLEND export")
    rig = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    for o in held:
        check(all(len([g for g in x.groups if g.weight > 0]) == 1 for x in o.data.vertices), "one bone per speck vertex", o.name)
        check(all(abs(sum(g.weight for g in x.groups) - 1) < 1e-6 for x in o.data.vertices), "full weight", o.name)
    for name, angle in (("chest", .5), ("head", .7)):
        p = rig.pose.bones[name]
        p.rotation_mode = "QUATERNION"
        p.rotation_quaternion = Quaternion((1, 0, 0), angle)
    bpy.context.view_layer.update()
    travel = 0
    for o in held:
        rest, edges, _ = worker.read_mesh(o)
        posed = worker.evaluated(o)
        length = lambda a: np.linalg.norm(a[edges[:, 0]] - a[edges[:, 1]], axis=1)
        # Float32 positions a few body heights away limit how exact this can be.
        check(np.abs(length(posed) / length(rest) - 1).max() < .01, "posed specks keep their shape", o.name)
        travel = max(travel, np.abs(posed - rest).max())
    check(travel > .01 * H, "posed specks follow the rig")

    # A rejection carries a code and a sentence.
    dest, failed = job(ROOT / "tests" / "fixtures" / "sphere.glb", tmp / "sphere", ["glb"], "deform")
    saved = json.loads((dest / "report.json").read_text(encoding="utf-8"))
    check(failed["status"] == "FAIL" and saved.get("reason_code") == "not_upright" and saved["advice"].endswith("."), "rejection is explained", saved.get("error", ""))
print("ALL MESSY MESH CHECKS PASSED")
