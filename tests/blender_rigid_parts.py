"""Rigid and ignored objects through the real pipeline.

blender --background --python-exit-code 1 --python tests/blender_rigid_parts.py
"""
import contextlib, io, json, sys, tempfile
from pathlib import Path
import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine"))
import worker


def check(label, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + label, detail, flush=True)
    if not ok:
        raise AssertionError(label + " " + str(detail))


def run(source, dest, *options):
    """Run the worker entry point; returns exit code, printed text and report."""
    sys.argv = ["blender", "--", "--input", str(source), "--output", str(dest), *options]
    out, code = io.StringIO(), 0
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        try:
            worker.main()
        except SystemExit as stop:
            code = stop.code
    report = dest / "report.json"
    return code, out.getvalue(), json.loads(report.read_text(encoding="utf-8")) if report.exists() else None


def place(name, centre, scale):
    o = bpy.context.object
    o.name = name
    o.location, o.scale = centre, scale
    return o


def build(path):
    """Mannequin with a hat, sword, belt, a banner taller than the body and a floor."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(ROOT / "examples" / "mannequin_T.glb"))
    body = next(o for o in bpy.context.scene.objects if o.type == "MESH")
    body.name = "Mannequin"
    m = np.array(body.matrix_world)
    v = np.array([c.co for c in body.data.vertices]) @ m[:3, :3].T + m[:3, 3]
    lo, hi = v.min(0), v.max(0)
    h, mid = hi[2] - lo[2], (lo + hi) / 2
    top = v[v[:, 2] > hi[2] - .05 * h].mean(0)
    tip = v[v[:, 0] > hi[0] - .06 * h].mean(0)
    waist = v[(abs(v[:, 2] - lo[2] - .55 * h) < .02 * h) & (abs(v[:, 0] - mid[0]) < .15 * h)]
    size = np.ptp(waist, axis=0) / 2
    bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=1, depth=2)
    place("Hat", (top[0], top[1], hi[2] + .02 * h), (.08 * h, .08 * h, .03 * h))
    bpy.ops.mesh.primitive_cube_add(size=2)
    place("Sword", (tip[0], tip[1], tip[2] + .25 * h), (.01 * h, .005 * h, .28 * h))
    bpy.ops.mesh.primitive_torus_add(major_radius=1, minor_radius=.08)
    place("Belt", waist.mean(0), (size[0] * 1.05, size[1] * 1.05, .1 * h))
    bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=12, radius=1)
    place("Banner", (mid[0], mid[1] + 1.2 * h, lo[2] + 1.5 * h), (.1 * h, .02 * h, 1.5 * h))
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=12, y_subdivisions=12, size=8 * h)
    place("Floor", (mid[0], mid[1], lo[2]), (1, 1, 1))
    bpy.context.view_layer.update()
    bpy.ops.export_scene.gltf(filepath=str(path), export_format="GLB")
    return h


def meshes():
    return {o.name: o for o in bpy.context.scene.objects if o.type == "MESH" and o.find_armature()}


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        source = tmp / "knight.glb"
        height = build(source)

        code, text, _ = run(source, tmp / "none", "--list-parts", "--rigid=banner")
        check("listing succeeds", code == 0, text[-600:] if code else "")
        for line in ('"Mannequin"', '| body', '--rigid "Hat"', '--rigid "Sword"', '--ignore "Floor"', "rigid on the nearest bone"):
            check("listing shows " + line, line in text, "" if line in text else text)
        check("listing writes nothing", not (tmp / "none").exists())

        code, _, report = run(source, tmp / "unknown", "--rigid=Helmet")
        check("unknown object is rejected with the valid names", code == 2 and "Hat" in report["error"] and "Mannequin" in report["error"], report["error"])

        options = ("--method=geometry", "--ignore=fl*")
        code, _, report = run(source, tmp / "bone", *options, "--rigid=banner=tail")
        check("unknown bone is rejected with the valid names", code == 2 and "hand.R" in report["error"], report["error"])

        dest = tmp / "rigged"
        code, text, report = run(source, dest, *options, "--rigid=HAT", "--rigid=sword", "--rigid=Belt", "--rigid=ban*=CHEST")
        check("model with a large far prop is accepted", code == 0 and report["status"] == "PASS", report.get("error", ""))
        check("body is the mannequin", report["body_mesh"] == "Mannequin", report["body_mesh"])
        check("height ignores the banner", abs(report["fit"]["height"] - height) < .02 * height, report["fit"]["height"])
        check("ignored object is recorded", report["ignored_objects"] == ["Floor"])
        rows = {r["name"]: r for r in report["rigid_objects"]}
        check("hat follows the head", rows["Hat"]["bone"] == "head", rows["Hat"])
        check("sword follows a hand", rows["Sword"]["bone"].startswith("hand."), rows["Sword"])
        check("belt follows the waist", rows["Belt"]["bone"] in ("pelvis", "spine"), rows["Belt"])
        check("banner uses the requested bone", rows["Banner"]["bone"] == "chest" and rows["Banner"]["chosen_by"] == "option", rows["Banner"])

        for f in ("blend", "fbx", "glb"):
            path = str(dest / ("character." + f))
            bpy.ops.wm.read_factory_settings(use_empty=True)
            if f == "blend":
                bpy.ops.wm.open_mainfile(filepath=path, load_ui=False)
            elif f == "fbx":
                bpy.ops.import_scene.fbx(filepath=path)
            else:
                bpy.ops.import_scene.gltf(filepath=path)
            found = meshes()
            check(f + " holds the body and the rigid objects only", set(found) == {"Mannequin", *rows}, sorted(found))
            for name, row in rows.items():
                groups = found[name].vertex_groups
                used = {tuple((groups[g.group].name, round(g.weight, 5)) for g in p.groups if g.weight > 0) for p in found[name].data.vertices}
                check(f"{f} {name} has one influence of 1", used == {((row["bone"], 1.),)}, used)

        # The GLB is the scene now. Pose it and compare all pairwise distances.
        rig = found["Hat"].find_armature()
        before = {n: worker.evaluated(found[n]) for n in rows}
        world = lambda o, p: p @ np.array(o.matrix_world)[:3, :3].T
        worker.pose_set(rig, [("pelvis", (0, 0, 1), 20), ("chest", (0, 0, 1), 35), ("head", (0, 0, 1), 55), ("spine", (1, 0, 0), 25),
                              ("upper_arm.L", (0, 1, 0), 40), ("upper_arm.R", (0, 1, 0), -40)])
        for name in rows:
            a, b = (world(found[name], p)[::3] for p in (before[name], worker.evaluated(found[name])))
            gaps = lambda p: np.linalg.norm(p[:, None] - p[None], axis=2)
            change = float(abs(gaps(a) - gaps(b)).max())
            check(name + " moves without changing shape", change < 1e-4 * height and abs(a - b).max() > .005 * height, change)
    print("BLENDER_RIGID_PARTS PASS", flush=True)


main()
