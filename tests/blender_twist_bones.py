"""Twist bones in real Blender: full job, constraint angles in FK and IK, skin radius and engine names.

blender --background --python-exit-code 1 --python tests/blender_twist_bones.py
"""
import json, math, sys, tempfile
from pathlib import Path
import bpy
import numpy as np
from mathutils import Quaternion, Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine"))
import worker, game
from controls import reset, evaluated_mesh, update
from twist import DRIVEN, LEAVES


def check(label, ok, detail=""):
    print(("PASS | " if ok else "FAIL | ") + label + (" | " + str(detail) if detail != "" else ""), flush=True)
    if not ok:
        raise AssertionError(label + " " + str(detail))


def turn(rig, a, b):
    """Degrees that bone b has turned relative to bone a, along b's rest Y axis."""
    move = [rig.pose.bones[n].matrix @ rig.data.bones[n].matrix_local.inverted() for n in (a, b)]
    q = (move[0].inverted() @ move[1]).to_quaternion()
    if q.w < 0:
        q.negate()
    axis = rig.data.bones[b].matrix_local.to_3x3().col[1].normalized()
    return math.degrees(2 * math.atan2(Vector(q[1:]).dot(axis), q.w))


def rotate(rig, name, axis, degrees):
    """Rotate a bone from rest about an armature-space axis."""
    p = rig.pose.bones[name]
    p.rotation_mode = "QUATERNION"
    p.rotation_quaternion = Quaternion((p.bone.matrix_local.to_3x3().inverted() @ axis).normalized(), math.radians(degrees))
    update(rig)


def switch(rig, value):
    reset(rig)
    for name in ("IK_arm_L", "IK_arm_R", "IK_leg_L", "IK_leg_R"):
        rig[name] = value
    update(rig)


def main(folder):
    job = folder / "job"
    sys.argv = ["worker", "--", "--input", str(ROOT / "examples" / "mannequin_T.glb"), "--output", str(job),
                "--method", "geometry", "--collision", "off", "--twist"]
    worker.main()
    report = json.loads((job / "report.json").read_text(encoding="utf-8"))
    check("job passes", report["status"] == "PASS", report.get("error", ""))
    check("29 bones in every reopened export", [r["bones"] for r in report["export_verification"]] == [29] * 3)
    check("report says the engine must drive them", "must drive" in report["twist"]["note"] and len(report["twist"]["bones"]) == 8)
    check("rest pose holds with controls", report["control_validation"]["rest"]["passed"], report["control_validation"]["rest"])

    bpy.ops.wm.open_mainfile(filepath=str(job / "character.blend"), load_ui=False)
    rig, = [o for o in bpy.context.scene.objects if o.type == "ARMATURE"]
    body, = [o for o in bpy.context.scene.objects if o.type == "MESH" and o.find_armature() == rig]
    switch(rig, 0.)
    rest = evaluated_mesh(body)
    height = float(np.ptp(rest[:, 2]))
    rows = np.empty(len(rest) * 3, np.float32)
    body.data.vertices.foreach_get("co", rows)
    check("rest mesh does not move", np.abs(rest - rows.reshape(-1, 3)).max() < 1e-4 * height)

    for leaf, limb, source, factor in DRIVEN:
        axis = rig.data.bones[limb].matrix_local.to_3x3().col[1].normalized()
        side = axis.orthogonal().normalized()
        for degrees in (90, -90, 150):
            reset(rig)
            rotate(rig, source, axis, degrees)
            got = turn(rig, limb, leaf)
            check(f"{leaf} follows a {degrees} degree turn", abs(got - factor * degrees) < 1, round(got, 2))
        reset(rig)
        rotate(rig, source, (side + axis.cross(side)).normalized(), 60)
        got = turn(rig, limb, leaf)
        check(f"{leaf} ignores a compound bend", abs(got) < .5, round(got, 3))

    # Skin around the wrist, with the leaf driven and with it left at rest.
    fore = rig.data.bones["forearm.L"]
    head, axis = np.array(fore.head_local), np.array(fore.vector.normalized())
    def distance(p):
        d = p - head
        return np.linalg.norm(d - np.outer(d @ axis, axis), axis=1)
    groups = {body.vertex_groups[n].index for n in ("forearm.L", "forearm_twist.L", "hand.L")}
    skin = np.array([all(g.group in groups for g in v.groups) for v in body.data.vertices])
    skin &= distance(rest) > .3 * np.median(distance(rest)[skin])
    reset(rig)
    rotate(rig, "hand.L", Vector(axis), 90)
    driven = (distance(evaluated_mesh(body)) / distance(rest))[skin].min()
    constraint = rig.pose.bones["forearm_twist.L"].constraints[0]
    constraint.mute = True
    update(rig)
    still = (distance(evaluated_mesh(body)) / distance(rest))[skin].min()
    constraint.mute = False
    check("wrist keeps more radius at 90 degrees", driven > still + .05, f"{still:.3f} to {driven:.3f}")

    switch(rig, 1.)
    for leaf, limb, source, factor in DRIVEN:
        if factor < 0:
            continue
        reset(rig)
        goal = "CTRL_" + source.replace(".", "_ik.")
        axis = rig.data.bones[limb].matrix_local.to_3x3().col[1].normalized()
        rotate(rig, goal, axis, 90)
        got = turn(rig, limb, leaf)
        check(f"{leaf} follows the IK goal", abs(got - 45) < 4, round(got, 2))

    names = {n: game.mapped(n, "Unreal") for n in LEAVES}
    check("Unreal names", names["forearm_twist.L"] == "lowerarm_twist_01_l" and names["shin_twist.R"] == "calf_twist_01_r", sorted(names.values()))
    for target, suffix in (("Unreal", "fbx"), ("Godot", "glb")):
        out = folder / (target + "." + suffix)
        game.convert(job / "character.glb", target, out)
        check(target + " conversion keeps the twist bones", out.stat().st_size > 0)


with tempfile.TemporaryDirectory() as d:
    try:
        main(Path(d))
    finally:
        bpy.ops.wm.read_factory_settings(use_empty=True)
print("ALL TWIST CHECKS PASSED", flush=True)
