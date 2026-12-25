"""Check the source comparison against Blender's own GLB importer and exporter.

blender --background --python-exit-code 1 --python tests/blender_source_fidelity.py
"""
import json, math, sys, tempfile
from pathlib import Path
import bpy
import numpy as np
from mathutils import Matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine"))
import fidelity, worker
from fit import Bone


def expect(ok, label, detail=""):
    if not ok:
        raise AssertionError(f"{label}: {detail}")
    print("PASS | " + label, flush=True)


def coords(o, matrix=None):
    a = np.empty(len(o.data.vertices) * 3, np.float32)
    o.data.vertices.foreach_get("co", a)
    m = np.array(matrix or Matrix.Identity(4))
    return a.reshape(-1, 3).astype(float) @ m[:3, :3].T + m[:3, 3]


def make_source(path, empty, inner, lopsided=True):
    """Mannequin with an image, two UV sets and a transformed Empty parent. Returns its true world vertices."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(ROOT / "examples" / "mannequin_T.glb"))
    o = next(x for x in bpy.context.scene.objects if x.type == "MESH")
    o.name = "Body"
    if lopsided:  # otherwise a mirrored copy would look the same
        for v in o.data.vertices:
            if v.co.x > 0:
                v.co.x *= 1.2
    o.data.uv_layers.new(name="Second")
    image = bpy.data.images.new("SkinTexture", 8, 8)
    image.pack()
    m = bpy.data.materials.new("SkinMaterial")
    m.use_nodes = True
    texture = m.node_tree.nodes.new("ShaderNodeTexImage")
    texture.image = image
    shader = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    m.node_tree.links.new(texture.outputs["Color"], shader.inputs["Base Color"])
    o.data.materials.clear()
    o.data.materials.append(m)
    parent = bpy.data.objects.new("Holder", None)
    bpy.context.collection.objects.link(parent)
    parent.matrix_world = empty
    o.parent = parent
    o.matrix_parent_inverse = Matrix.Identity(4)
    o.matrix_basis = inner
    bpy.context.view_layer.update()
    truth = coords(o, o.matrix_world)
    bpy.ops.export_scene.gltf(filepath=str(path), export_format="GLB")
    return truth


def rig_and_export(path, folder, change=None):
    """Import as the engine does, bind a two-bone rig and export. change edits the mesh after the fingerprint."""
    meshes = worker.import_model(path)
    data = {o: worker.read_mesh(o) for o in meshes}
    source = fidelity.take(meshes, data)
    if isinstance(source, Exception):
        raise source
    v = data[meshes[0]][0]
    lo, hi = v.min(0), v.max(0)
    middle = (lo + hi) / 2
    top, bottom = middle.copy(), middle.copy()
    top[2], bottom[2] = hi[2], lo[2]
    bones = [Bone("lower", bottom, middle, None, "torso"), Bone("upper", middle, top, "lower", "torso")]
    if change:
        change(meshes[0])
    rig = worker.create_rig(bones)
    share = np.clip((v[:, 2] - lo[2]) / (hi[2] - lo[2]), 0, 1)
    worker.bind(meshes[0], rig, bones, np.stack([1 - share, share], 1))
    folder.mkdir()
    worker.export_files(rig, meshes, folder, ["glb"])
    height = float(hi[2] - lo[2])
    return source, folder / "character.glb", height


def turn(degrees, axis):
    return Matrix.Rotation(math.radians(degrees), 4, axis)


CASES = {
    "rotated Empty parent": (Matrix.Translation((.3, -2, .5)) @ turn(37, "Z") @ turn(12, "X"), Matrix.Identity(4)),
    "0.01 scale": (Matrix.Scale(.01, 4), Matrix.Translation((5, 0, 0)) @ Matrix.Scale(100, 4)),
    "mirrored scale": (turn(90, "Z"), Matrix.Translation((0, .4, 0)) @ Matrix.Diagonal((-1, 1, 1, 1))),
}


def drop_uv(o):
    o.data.uv_layers.remove(o.data.uv_layers[-1])


def drop_material(o):
    o.data.materials.clear()


def drop_image(o):
    tree = o.data.materials[0].node_tree
    for node in [n for n in tree.nodes if n.type == "TEX_IMAGE"]:
        tree.nodes.remove(node)


def shift(o):
    o.data.transform(Matrix.Translation((0, .01, 0)))


with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
    folder = Path(folder)
    for i, (label, (empty, inner)) in enumerate(CASES.items()):
        path = folder / f"case{i}.glb"
        truth = make_source(path, empty, inner)
        source, glb, height = rig_and_export(path, folder / f"case{i}")
        s = source[0]
        expect(len(s["uv_layers"]) == 2 and s["materials"] == ["SkinMaterial"] and len(s["images"]) == 1,
               label + ": fingerprint lists UV sets, material and image", fidelity.summary(source))
        off = max(fidelity.rest_shift(truth, s["points"].astype(float), height))
        expect(off < 1e-4, label + ": fingerprint is at the true world position", off)
        off = max(fidelity.rest_shift(truth, fidelity.read_glb(glb)[0]["points"], height))
        expect(off < 1e-4, label + ": exported rest pose is at the true world position", off)
        found = fidelity.check(glb, source, None, height)
        expect(found["status"] == "PASS", label + ": export matches the source", found)

    path = folder / "case0.glb"
    for change, check in ((drop_uv, "UV sets"), (drop_material, "materials"), (drop_image, "images"), (shift, "rest position")):
        source, glb, height = rig_and_export(path, folder / change.__name__, change)
        found = fidelity.check(glb, source, None, height)
        bad = {r["check"] for r in found["table"] if r["status"] != "PASS"}
        expect(found["status"] == "WARNING" and check in bad, "reported: " + check, found)

    # The whole engine on a body lying down inside a rotated, scaled Empty.
    path = folder / "lying.glb"
    make_source(path, turn(90, "X") @ Matrix.Scale(.01, 4), Matrix.Scale(100, 4), lopsided=False)
    sys.argv = ["blender", "--", "--input", str(path), "--output", str(folder / "job"), "--formats", "glb", "--rig", "deform",
                "--method", "geometry", "--hands", "body", "--collision", "off"]
    worker.main()
    report = json.loads((folder / "job" / "report.json").read_text(encoding="utf-8"))
    found = report["source_fidelity"]
    expect(report["orientation"]["rotated"], "engine turned the model upright", report["orientation"])
    expect(found["status"] == "PASS" and found["table"], "engine job: export matches the source after the turn", found)
    expect(not any("Exported GLB" in w for w in report["warnings"]), "engine job: no false warning", report["warnings"])
print("All source fidelity checks passed", flush=True)
