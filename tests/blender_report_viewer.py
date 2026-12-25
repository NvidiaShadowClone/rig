"""The report viewer must read Blender's own GLB and pose it as Blender does. Run inside Blender 4.3."""
import sys, tempfile
from pathlib import Path
import bpy, numpy as np
from mathutils import Matrix, Vector
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tests"), str(ROOT / "engine"), str(ROOT)]
from mesh_tools import load_glb, edges_of
from fit import fit, sampled_surface
from weights import geometry_weights
from worker import create_rig, export_files
import report_mesh


def check(name, ok, detail=""):
    print("VIEWER", "PASS" if ok else "FAIL", name, detail, flush=True)
    if not ok:
        raise AssertionError(name)


bpy.ops.wm.read_factory_settings(use_empty=True)
v, t = load_glb(ROOT / "examples" / "mannequin_A.glb")
bones = fit(v, sampled_surface(v, t))[0]
w = geometry_weights(v, bones, edges_of(t))[0]
rig = create_rig(bones)
me = bpy.data.meshes.new("Body")
me.from_pydata(v.tolist(), [], t.tolist())
ob = bpy.data.objects.new("Body", me)
bpy.context.scene.collection.objects.link(ob)
for i, b in enumerate(bones):
    group = ob.vertex_groups.new(name=b.name)
    for j in np.flatnonzero(w[:, i] > 0):
        group.add([int(j)], float(w[j, i]), "REPLACE")
ob.modifiers.new("Rig", "ARMATURE").object = rig
ob.parent = rig
bpy.context.view_layer.update()
with tempfile.TemporaryDirectory() as d:
    export_files(rig, [ob], Path(d), ["glb"])
    data = report_mesh.extract(Path(d) / "character.glb")
    html, script = report_mesh.section(d)
check("report section", 'id="skin-data"' in html and "boneMatrices" in script)

p = np.array(report_mesh.decode(data["positions"], "f")).reshape(-1, 3)
joints = np.array(report_mesh.decode(data["joints"], "B")).reshape(-1, 4)
weights = np.array(report_mesh.decode(data["weights"], "B")).reshape(-1, 4) / 255
check("bone names", {b["name"] for b in data["bones"]} == {b.name for b in bones})
check("no unweighted vertices", data["unweighted"] == 0)
at = {b.name: b for b in bones}
gap = max(np.linalg.norm(at[b["name"]].head - b["head"]) for b in data["bones"])
check("bone heads", gap < 1e-4, f"{gap:.2g}")
tree = all((data["bones"][b["parent"]]["name"] if b["parent"] >= 0 else None) == at[b["name"]].parent for b in data["bones"])
check("bone parents", tree)
where = {tuple(np.round(x, 4)): i for i, x in enumerate(v)}
source = np.array([where.get(tuple(np.round(x, 4)), -1) for x in p.astype(float)])
found = source >= 0
check("rest vertices", found.mean() > .9, f"{found.mean():.3f} matched")
check("four test poses", [x["name"] for x in data["poses"]] == ["Arms up", "Squat", "Elbow bend", "Head turn"])

height = np.ptp(v[:, 2])
for preset in data["poses"]:
    for bone in rig.pose.bones:
        bone.matrix_basis = Matrix.Identity(4)
    for i, axis, degrees in preset["parts"]:
        bone = rig.pose.bones[data["bones"][i]["name"]]
        rest = bone.bone.matrix_local.to_3x3()
        bone.matrix_basis = (rest.inverted() @ Matrix.Rotation(np.radians(degrees), 3, Vector(axis)) @ rest).to_4x4()
    bpy.context.view_layer.update()
    # The bone matrices are Blender's; blending them with the page's weights checks both the pose and the weights.
    m = np.array([rig.pose.bones[b["name"]].matrix @ rig.pose.bones[b["name"]].bone.matrix_local.inverted() for b in data["bones"]])
    blend = (m[joints] * weights[:, :, None, None]).sum(1)
    mine = np.einsum("nij,nj->ni", blend, np.c_[p, np.ones(len(p))])[:, :3]
    evaluated = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    real = np.empty(3 * len(evaluated.vertices))
    evaluated.vertices.foreach_get("co", real)
    error = np.linalg.norm(mine[found] - real.reshape(-1, 3)[source[found]], axis=1).max()
    # The page stores weights in 1/255 steps, so allow half a percent of body height.
    check(preset["name"], error < .005 * height, f"largest difference {error / height:.5f} of height")
    r, move = {}, {}
    turns = {i: np.array(Matrix.Rotation(np.radians(a), 3, Vector(x))) for i, x, a in preset["parts"]}
    for i, b in enumerate(data["bones"]):
        head = np.array(b["head"]); r[i] = turns.get(i, np.eye(3)); move[i] = head - r[i] @ head
        if b["parent"] >= 0:
            q = b["parent"]; r[i], move[i] = r[q] @ r[i], r[q] @ move[i] + move[q]
    drift = max(max(np.abs(r[i] - m[i][:3, :3]).max(), np.abs(move[i] - m[i][:3, 3]).max()) for i in r)
    check(preset["name"] + " bone matrices", drift < 1e-3, f"{drift:.2g}")
print("VIEWER ALL PASS", flush=True)
