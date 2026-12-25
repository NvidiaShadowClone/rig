"""Engine bone names through real FBX and GLB export. Run inside Blender:
blender --background --python-exit-code 1 --python tests/blender_bone_names.py"""
import json, struct, subprocess, sys, tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "engine"), str(ROOT / "tests")]
import bpy
import numpy as np
from fit import Bone, FitError, fit, sampled_surface
from hands import DIGITS
from mesh_tools import load_glb
from naming import SCHEMES, names, renamed
from worker import bind, create_rig, export_files, verify_exports, vertex_snapshot


def check(ok, label):
    if not ok:
        raise AssertionError(label)
    print("OK", label, flush=True)


def skeletons():
    v, t = load_glb(ROOT / "examples" / "mannequin_T.glb")
    body, notes = fit(v, sampled_surface(v, t))
    full, h = list(body), notes["height"]
    for side in "LR":
        hand = next(b for b in body if b.name == "hand." + side)
        along = (hand.tail - hand.head) / np.linalg.norm(hand.tail - hand.head)
        for k, digit in enumerate(DIGITS):
            start, parent = hand.tail + np.array([0, (k - 2) * .02 * h, 0]), hand.name
            for i in (1, 2, 3):
                end = start + along * .015 * h
                full.append(Bone(f"{digit}.{i:02d}.{side}", start, end, parent, "digit." + side + "." + digit))
                start, parent = end, full[-1].name
    return body, full, h


def character(bones, height):
    """The skeleton with one small cube skinned to every bone."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    corner = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * .004 * height
    quads = np.array([[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]])
    points = np.concatenate([corner + (b.head + b.tail) / 2 for b in bones])
    faces = np.concatenate([quads + 8 * i for i in range(len(bones))])
    mesh = bpy.data.meshes.new("Body")
    mesh.from_pydata(points.tolist(), [], faces.tolist())
    mesh.update()
    body = bpy.data.objects.new("Body", mesh)
    bpy.context.collection.objects.link(body)
    rig = create_rig(bones)
    bind(body, rig, bones, np.repeat(np.eye(len(bones), dtype=np.float32), 8, axis=0))
    bpy.context.view_layer.update()
    return rig, body


def state(rig, body):
    return ({b.name: b.parent.name if b.parent else None for b in rig.data.bones},
            [g.name for g in body.vertex_groups], sorted(p.name for p in rig.pose.bones))


def glb_document(path):
    data = path.read_bytes()
    return json.loads(data[20:20 + struct.unpack_from("<I", data, 12)[0]])


def glb_joints(path):
    doc = glb_document(path)
    return {doc["nodes"][j]["name"] for skin in doc["skins"] for j in skin["joints"]}


def worker(source, dest, *extra):
    run = subprocess.run([bpy.app.binary_path, "--background", "--factory-startup", "--disable-autoexec", "-t", "2",
                          "--python-exit-code", "1", "--python", str(ROOT / "engine" / "worker.py"), "--",
                          "--input", str(source), "--output", str(dest), *extra],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    if run.returncode:
        print(run.stdout[-6000:], flush=True)
    check(run.returncode == 0, "worker accepted " + Path(source).name + " " + " ".join(extra))
    return json.loads((dest / "report.json").read_text(encoding="utf-8"))


def main():
    body_bones, full_bones, height = skeletons()
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        for bones in (body_bones, full_bones):
            for scheme in SCHEMES:
                label = f"{scheme} {len(bones)} bones"
                table = names(scheme)
                rig, body = character(bones, height)
                before = state(rig, body)
                stage = folder / label.replace(" ", "_")
                stage.mkdir()
                snapshot = vertex_snapshot([body], bones)
                export_files(rig, [body], stage, ["blend", "fbx", "glb"], names=table)
                check(state(rig, body) == before, label + ": native names restored after export")
                check(glb_joints(stage / "character.glb") == {table[b.name] for b in bones}, label + ": GLB joint names")
                records = verify_exports(stage, ["blend", "fbx", "glb"], bones, snapshot, height, names=table)
                check([r["status"] for r in records] == ["PASS"] * 3, label + ": BLEND native, FBX and GLB renamed")
                if scheme == "unreal":
                    try:
                        verify_exports(stage, ["glb"], bones, snapshot, height)
                    except FitError as exc:
                        check("hierarchy" in str(exc), label + ": verification rejects unexpected names")
                    else:
                        raise AssertionError("native names accepted for a renamed file")

        rig, body = character(full_bones, height)
        before = state(rig, body)
        try:
            with renamed(rig, [body], names("mixamo")):
                check("mixamorig:LeftArm" in rig.pose.bones and "mixamorig:LeftArm" in body.vertex_groups, "bones and groups renamed together")
                raise OSError("export failed")
        except OSError:
            check(state(rig, body) == before, "native names restored after a failed export")

        body.name = "Head"
        stage = folder / "head_mesh"
        stage.mkdir()
        snapshot = vertex_snapshot([body], full_bones)
        moved = export_files(rig, [body], stage, ["blend", "fbx", "glb"], names=names("unity"))
        check(moved == {"Head": "Head_mesh"} and body.name == "Head" and state(rig, body) == before, "mesh named Head is renamed only for the export")
        nodes = [n["name"] for n in glb_document(stage / "character.glb")["nodes"]]
        check(nodes.count("Head") == 1 and "Head_mesh" in nodes, "GLB node names do not clash")
        verify_exports(stage, ["fbx"], full_bones, snapshot, height, names=names("unity"))
        check([o.name for o in bpy.context.scene.objects if o.type == "MESH"] == ["Head_mesh"], "FBX mesh name does not clash")

        rig, body = character(full_bones, height)
        before = state(rig, body)
        clash = names("unity")
        clash["hand.R"] = clash["hand.L"]
        try:
            with renamed(rig, [body], clash):
                raise AssertionError("name clash not detected")
        except ValueError:
            check(state(rig, body) == before, "name clash refused and undone")

        report = worker(ROOT / "examples" / "mannequin_T.glb", folder / "job", "--method", "geometry", "--names", "unreal")
        check(report["bone_names"]["scheme"] == "unreal" and report["bone_names"]["map"]["upper_arm.L"] == "upperarm_l", "report records the scheme")
        check(len(report["export_verification"]) == 3, "controlled BLEND, FBX and GLB verified")
        joints = glb_joints(folder / "job" / "character.glb")
        check(joints == set(report["bone_names"]["map"].values()), "job GLB uses Unreal names")

        kept = worker(folder / "job" / "character.glb", folder / "kept", "--formats", "glb", "--names", "unity")
        check(kept["bone_names"] == {"scheme": "source", "requested": "unity"}, "preserved rig is reported as not renamed")
        check(any("unity names were not applied" in w for w in kept["warnings"]), "preserved rig warns")
        check(glb_joints(folder / "kept" / "character.glb") == joints, "preserved rig keeps its names")
        plain = worker(folder / "job" / "character.glb", folder / "plain", "--formats", "glb")
        check(plain["bone_names"] == {"scheme": "source", "requested": "autorig"}, "preserved rig without --names is reported as source")
    print("Bone name checks passed", flush=True)


main()
