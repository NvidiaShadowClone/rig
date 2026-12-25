"""Engine bone names for FBX and GLB. No Blender needed."""
import argparse, ast, sys, tempfile, unittest
from pathlib import Path
from unittest.mock import MagicMock, patch
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "engine")]
import autorig
from fit import Bone, fit, sampled_surface
from hands import DIGITS
from mesh_tools import load_glb
from naming import SCHEMES, names, rename_bones, renamed

ENGINES = [s for s in SCHEMES if s != "autorig"]
SIDE = {"mixamo": ("mixamorig:Left", "mixamorig:Right"), "unreal": ("_l", "_r"), "unity": ("Left", "Right"),
        "vrm": ("left", "right"), "godot": ("Left", "Right")}


def skeletons():
    """The 21 bones the real fitter returns, and the 51 with every digit."""
    v, t = load_glb(ROOT / "examples" / "mannequin_T.glb")
    body = fit(v, sampled_surface(v, t))[0]
    full = list(body)
    for side in "LR":
        for digit in DIGITS:
            parent = "hand." + side
            for i in (1, 2, 3):
                full.append(Bone(f"{digit}.{i:02d}.{side}", body[0].head, body[0].tail, parent, "digit"))
                parent = full[-1].name
    return body, full


class TableTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.body, cls.full = skeletons()

    def test_every_native_bone_has_a_unique_name(self):
        self.assertEqual((len(self.body), len(self.full)), (21, 51))
        for scheme in SCHEMES:
            table = names(scheme)
            self.assertEqual(set(table), {b.name for b in self.full}, scheme)
            self.assertEqual(len({n.lower() for n in table.values()}), 51, scheme)

    def test_sides_are_never_swapped(self):
        for scheme in ENGINES:
            table = names(scheme)
            left, right = SIDE[scheme]
            has = str.endswith if scheme == "unreal" else str.startswith
            for native, new in table.items():
                self.assertEqual(has(new, left), native.endswith(".L"), (scheme, native, new))
                self.assertEqual(has(new, right), native.endswith(".R"), (scheme, native, new))
                if native.endswith(".L"):
                    self.assertEqual(new.replace(left, right), table[native[:-1] + "R"])

    def test_names_that_are_easy_to_get_wrong(self):
        rows = {
            "mixamo": ("mixamorig:Spine1", "mixamorig:LeftArm", "mixamorig:LeftLeg", "mixamorig:LeftToeBase",
                       "mixamorig:LeftHandThumb1", "mixamorig:LeftHandThumb2", "mixamorig:LeftHandPinky3"),
            "unreal": ("spine_02", "upperarm_l", "calf_l", "ball_l", "thumb_01_l", "thumb_02_l", "pinky_03_l"),
            "unity": ("Chest", "LeftUpperArm", "LeftLowerLeg", "LeftToes",
                      "LeftThumbProximal", "LeftThumbIntermediate", "LeftLittleDistal"),
            "vrm": ("chest", "leftUpperArm", "leftLowerLeg", "leftToes",
                    "leftThumbMetacarpal", "leftThumbProximal", "leftLittleDistal"),
            "godot": ("Chest", "LeftUpperArm", "LeftLowerLeg", "LeftToes",
                      "LeftThumbMetacarpal", "LeftThumbProximal", "LeftLittleDistal")}
        native = ("chest", "upper_arm.L", "shin.L", "toe.L", "thumb.01.L", "thumb.02.L", "pinky.03.L")
        for scheme, row in rows.items():
            self.assertEqual(tuple(names(scheme)[n] for n in native), row)

    def test_body_rig_has_the_bones_vrm_and_godot_require(self):
        limbs = ["UpperLeg", "LowerLeg", "Foot", "UpperArm", "LowerArm", "Hand"]
        body = [b.name for b in self.body]
        vrm = {names("vrm")[n] for n in body}
        self.assertLessEqual({"hips", "spine", "head"} | {s + x for s in ("left", "right") for x in limbs}, vrm)
        godot = {names("godot")[n] for n in body}
        self.assertLessEqual({"Hips", "Spine", "Head"} | {s + x for s in ("Left", "Right") for x in limbs + ["Shoulder"]}, godot)

    def test_hierarchy_is_preserved(self):
        for scheme in SCHEMES:
            table = names(scheme)
            for bones in (self.body, self.full):
                new = rename_bones(bones, table)
                self.assertEqual([(b.name, b.parent) for b in new],
                                 [(table[b.name], table[b.parent] if b.parent else None) for b in bones])
                back = rename_bones(new, {v: k for k, v in table.items()})
                self.assertEqual([(b.name, b.parent) for b in back], [(b.name, b.parent) for b in bones])

    def test_unknown_scheme_is_refused(self):
        with self.assertRaises(ValueError):
            names("maya")


class Item:
    """Stands in for a Blender bone or vertex group: a clash gets a .001 suffix."""
    def __init__(self, owner, name, follow=()):
        self.owner, self._name, self.follow = owner, name, follow

    @property
    def name(self):
        return self._name

    @name.setter
    def name(self, new):
        old, taken = self._name, {i._name for i in self.owner if i is not self}
        self._name = new + ".001" if new in taken else new
        for groups in self.follow:
            if old in groups:
                groups[old].name = self._name


class Items(list):
    def __contains__(self, name):
        return any(i.name == name for i in self)

    def __getitem__(self, name):
        return next(i for i in self if i.name == name)


class Thing:
    pass


def scene(native, follow, extra=()):
    """Blender may rename the vertex groups along with a bone; both cases must work."""
    mesh, rig = Thing(), Thing()
    mesh.name, mesh.vertex_groups = "Body", Items()
    mesh.vertex_groups.extend(Item(mesh.vertex_groups, n) for n in native)
    rig.name, rig.data = "Rig", Thing()
    rig.data.bones = Items()
    rig.data.bones.extend(Item(rig.data.bones, n, [mesh.vertex_groups] if follow else ()) for n in [*native, *extra])
    return rig, mesh


class RenameTests(unittest.TestCase):
    def state(self, rig, mesh):
        return [b.name for b in rig.data.bones], [g.name for g in mesh.vertex_groups]

    def test_round_trip_restores_names(self):
        for scheme in SCHEMES:
            for follow in (False, True):
                table = names(scheme)
                rig, mesh = scene(table, follow)
                before = self.state(rig, mesh)
                with renamed(rig, [mesh], table):
                    self.assertEqual(self.state(rig, mesh), (list(table.values()),) * 2)
                self.assertEqual(self.state(rig, mesh), before)

    def test_names_come_back_when_the_export_fails(self):
        table = names("unreal")
        rig, mesh = scene(table, True)
        before = self.state(rig, mesh)
        with self.assertRaises(OSError), renamed(rig, [mesh], table):
            raise OSError("disk full")
        self.assertEqual(self.state(rig, mesh), before)

    def test_a_name_clash_is_an_error_and_is_undone(self):
        table = names("unity")
        rig, mesh = scene(table, True, extra=["LeftHand"])
        before = self.state(rig, mesh)
        with self.assertRaises(ValueError):
            with renamed(rig, [mesh], table):
                self.fail("must not export")
        self.assertEqual(self.state(rig, mesh), before)

    def test_bones_outside_the_table_keep_their_names(self):
        table = names("godot")
        rig, mesh = scene(table, True, extra=["thigh_twist.L"])
        with renamed(rig, [mesh], table):
            self.assertIn("thigh_twist.L", rig.data.bones)
        self.assertEqual(rename_bones([Bone("thigh_twist.L", 0, 0, "thigh.L", "")], table)[0].parent, "LeftUpperLeg")


    def test_objects_named_like_a_bone_step_aside(self):
        table = names("unity")
        rig, mesh = scene(table, True)
        rig.name = "Hips"
        others = [Thing() for _ in range(4)]
        for o, name in zip(others, ("Head", "head", "Neck", "Neck_mesh")):
            o.name, o.vertex_groups = name, Items()
        everything = [rig, mesh, *others]
        before = [o.name for o in everything]
        with self.assertRaises(OSError), renamed(rig, [mesh, *others], table) as moved:
            inside = [o.name for o in everything]
            self.assertEqual(inside, ["Hips_rig", "Body", "Head_mesh", "head_mesh2", "Neck_mesh2", "Neck_mesh"])
            self.assertEqual(moved, {a: b for a, b in zip(before, inside) if a != b})
            raise OSError("disk full")
        self.assertEqual([o.name for o in everything], before)

    def test_native_export_leaves_objects_alone(self):
        table = names("autorig")
        rig, mesh = scene(table, True)
        mesh.name = "head"
        with renamed(rig, [mesh], table) as moved:
            self.assertEqual((mesh.name, moved), ("head", {}))


class WorkerTests(unittest.TestCase):
    """Worker code with Blender replaced by stand-ins. Real exports need blender_bone_names.py."""
    def setUp(self):
        fakes = {m: MagicMock() for m in ("bpy", "mathutils", "mathutils.kdtree", "mathutils.bvhtree", "preserve")}
        # patch.dict also forgets the engine modules imported here against the stand-ins.
        patcher = patch.dict(sys.modules, fakes)
        patcher.start()
        self.addCleanup(patcher.stop)
        import worker
        self.worker = worker

    def args(self, folder, **changes):
        return argparse.Namespace(**{**dict(input=Path("a.obj"), output=Path(folder), formats=["blend", "fbx", "glb"],
                                            names="unity", rig="deform", validation="strict"), **changes})

    def test_rigged_input_is_reported_as_source(self):
        for scheme, warnings in (("autorig", 0), ("unity", 1)):
            report = {"warnings": [], "bone_names": {"scheme": scheme}}
            with patch.object(self.worker, "import_model", return_value=None):
                self.worker.solve(self.args("out", names=scheme), report, 0)
            self.assertEqual(report["bone_names"], {"scheme": "source", "requested": scheme})
            self.assertEqual(len(report["warnings"]), warnings)

    def finish(self, folder, verify, **changes):
        """Run the last part of solve(), from the export on, as it stands in worker.py."""
        solve = next(n for n in ast.parse((ROOT / "engine" / "worker.py").read_text(encoding="utf-8")).body
                     if isinstance(n, ast.FunctionDef) and n.name == "solve")
        first = max(i for i, n in enumerate(solve.body) if isinstance(n, ast.Try))
        args = self.args(folder, **changes)
        rig, mesh = scene(names("autorig"), True)
        mesh.name = "Head"
        stage = Path(folder) / ".staging"
        stage.mkdir()
        report = {"status": "FAIL", "warnings": [], "bone_names": {"scheme": args.names}}
        ops = self.worker.bpy.ops
        def write(filepath, **_):
            Path(filepath).write_text(mesh.name + " " + " ".join(b.name for b in rig.data.bones), encoding="utf-8")
        ops.wm.save_as_mainfile.side_effect = ops.export_scene.fbx.side_effect = ops.export_scene.gltf.side_effect = write
        rig.select_set = mesh.select_set = lambda on: None
        scope = dict(vars(self.worker), args=args, report=report, stage=stage, rig=rig, meshes=[mesh], front=-1,
                     bones=[Bone(n, 0, 0, None, "") for n in names("autorig")], notes={"height": 1.},
                     vertex_snapshot=MagicMock(), verify_exports=verify)
        try:
            exec(compile(ast.Module(solve.body[first:], []), "worker.py", "exec"), scope)
        finally:
            self.report = report
        return report

    def test_export_renames_and_reports(self):
        with tempfile.TemporaryDirectory() as folder:
            report = self.finish(folder, MagicMock(return_value=[]))
            text = {f: (Path(folder) / ("character." + f)).read_text(encoding="utf-8").split() for f in ("blend", "fbx", "glb")}
        self.assertEqual(text["blend"], ["Head", *names("autorig").values()])
        self.assertEqual(text["fbx"], ["Head_mesh", *names("unity").values()])
        self.assertEqual(text["glb"], text["fbx"])
        self.assertEqual(report["status"], "PASS")
        self.assertEqual(report["bone_names"], {"scheme": "unity", "files": ["character.fbx", "character.glb"],
                                                "map": names("unity"), "renamed_objects": {"Head": "Head_mesh"}})
        self.assertIn("Head to Head_mesh", report["warnings"][0])

    def test_rejected_job_lists_no_renamed_files(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(RuntimeError):
                self.finish(folder, MagicMock(side_effect=RuntimeError("rejected")))
            self.assertEqual(list(Path(folder).iterdir()), [])
        self.assertEqual(self.report["bone_names"], {"scheme": "unity"})

    def test_blend_only_job_warns(self):
        with tempfile.TemporaryDirectory() as folder:
            report = self.finish(folder, MagicMock(return_value=[]), formats=["blend"])
        self.assertEqual(report["bone_names"]["files"], [])
        self.assertIn("BLEND keeps", report["warnings"][0])


class LauncherTests(unittest.TestCase):
    def test_command_passes_the_scheme(self):
        cmd = autorig.command("blender", "a.glb", "out", ["fbx"], names="vrm")
        self.assertEqual(cmd[cmd.index("--names") + 1], "vrm")
        cmd = autorig.command("blender", "a.glb", "out", ["fbx"])
        self.assertEqual(cmd[cmd.index("--names") + 1], "autorig")

    def test_job_passes_the_scheme(self):
        seen = []
        def command(*a, **k):
            seen.append(k.get("names"))
            return [sys.executable, "-c", "raise SystemExit(2)"]
        with tempfile.TemporaryDirectory() as d, patch.object(autorig, "command", command):
            autorig.run_job("blender", Path("hero.glb"), Path(d), ["glb"], emit=lambda s: None, names="unity")
        self.assertEqual(seen, ["unity"])

    def test_cli_and_worker_offer_the_same_schemes(self):
        self.assertEqual(autorig.NAME_SCHEMES, SCHEMES)

    def test_naming_module_needs_no_blender(self):
        tree = ast.parse((ROOT / "engine" / "naming.py").read_text(encoding="utf-8"))
        found = {n.module if isinstance(n, ast.ImportFrom) else n.names[0].name
                 for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))}
        self.assertLessEqual(found, {"contextlib", "dataclasses"})


if __name__ == "__main__":
    unittest.main()
