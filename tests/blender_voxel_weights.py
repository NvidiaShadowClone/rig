"""Run in Blender: --background --python-exit-code 1 --python tests/blender_voxel_weights.py

Checks when solve() tries voxel weights: not when heat works, as an extra
candidate when heat fails in auto mode, and alone with --method voxel.
"""
import json, sys, tempfile
from pathlib import Path
import bpy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine"))
import worker

SOURCE = ROOT / "examples" / "mannequin_T.glb"
CHECKS = ("nonfinite", "unweighted", "bad_sums", "negative", "excess_influences", "outside_local_mask")


def check(name, passed, detail=""):
    print("CHECK", "ok  " if passed else "FAIL", name, detail, flush=True)
    if not passed:
        raise AssertionError(name + " " + str(detail))


def solve(folder, method):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    before = sys.argv
    sys.argv = ["blender", "--", "--input", str(SOURCE), "--output", str(folder), "--formats", "glb",
                "--method", method, "--rig", "deform"]
    try:
        worker.main()
    except SystemExit:
        pass
    finally:
        sys.argv = before
    return json.loads((Path(folder) / "report.json").read_text(encoding="utf-8"))


def voxel_names(report):
    return sorted(n for n in report["candidates"] if n.startswith("voxel"))


def broken_heat(*_):
    raise RuntimeError("heat disabled by this test")


with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    r = solve(tmp / "heat", "auto")
    check("auto run passes", r["status"] == "PASS", r.get("error", ""))
    check("heat was used", "heat_masked" in r["candidates"], sorted(r["candidates"]))
    check("no voxel work when heat works", not voxel_names(r) and "voxel" not in r)

    r = solve(tmp / "voxel", "voxel")
    check("voxel-only run passes", r["status"] == "PASS", r.get("error", ""))
    check("only voxel candidates", sorted(r["candidates"]) == ["voxel", "voxel_smooth_18", "voxel_smooth_6"], sorted(r["candidates"]))
    check("a voxel candidate was selected", r["selected_method"].startswith("voxel"), r["selected_method"])
    check("voxel weights are valid", all(c["weights"][k] == 0 for c in r["candidates"].values() for k in CHECKS))
    check("every bone found voxels", not r["voxel"]["bones_without_voxels"], r["voxel"])

    original = worker.heat
    worker.heat = broken_heat
    try:
        r = solve(tmp / "fallback", "auto")
    finally:
        worker.heat = original
    check("run without heat passes", r["status"] == "PASS", r.get("error", ""))
    check("heat failure is reported", any("Heat unavailable" in w for w in r["warnings"]), r["warnings"])
    check("voxel joins geometry", len(voxel_names(r)) == 3 and "geometry" in r["candidates"], sorted(r["candidates"]))
    for name, c in r["candidates"].items():
        print("SCORE %-20s %s %.3f" % (name, c["passed"], c.get("score", float("nan"))), flush=True)
    print("SELECTED", r["selected_method"], flush=True)
print("voxel weights: all checks passed", flush=True)
