"""Version differences in engine/compat.py, checked with fake operators. No Blender needed."""
import re, sys, types, unittest
from pathlib import Path
from unittest.mock import patch
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "engine")]
import numpy as np
import autorig, compat


class Operator:
    """Behaves like bpy.ops: a missing operator still gives a proxy, get_rna_type raises."""
    def __init__(self, *arguments, exists=True, error=None):
        self.arguments, self.exists, self.error, self.calls = set(arguments), exists, error, []

    def get_rna_type(self):
        if not self.exists:
            raise KeyError("not found")

    def __call__(self, **kw):
        if not self.exists:
            raise AttributeError("could not be found")
        unknown = set(kw) - self.arguments
        if unknown:
            raise TypeError(f"unrecognized {unknown}")
        self.calls.append(kw)
        if self.error:
            raise RuntimeError(self.error)
        return {"FINISHED"}


def legacy(**kw):
    return Operator("filepath", "use_anim", "use_image_search", **kw)


def modern(**kw):
    return Operator("filepath", "use_anim", **kw)


class FbxTests(unittest.TestCase):
    def run_import(self, old, new, reset=None):
        ops = types.SimpleNamespace(import_scene=types.SimpleNamespace(fbx=old), wm=types.SimpleNamespace(fbx_import=new))
        with patch.dict(sys.modules, bpy=types.SimpleNamespace(ops=ops)):
            return compat.import_fbx(Path("hero.fbx"), reset)

    def test_43_call_is_unchanged(self):
        old, new = legacy(), modern(exists=False)
        self.assertEqual(self.run_import(old, new), "legacy")
        self.assertEqual(old.calls, [dict(filepath="hero.fbx", use_anim=True, use_image_search=False)])

    def test_legacy_is_used_when_both_exist(self):
        old, new = legacy(), modern()
        self.assertEqual(self.run_import(old, new, lambda: self.fail("reset")), "legacy")
        self.assertEqual(new.calls, [])

    def test_unreadable_file_uses_new_importer_after_a_reset(self):
        resets = []
        old, new = legacy(error="ASCII FBX files are not supported"), modern()
        self.assertEqual(self.run_import(old, new, lambda: resets.append(len(new.calls))), "native")
        self.assertEqual(resets, [0])
        self.assertEqual(new.calls, [dict(filepath="hero.fbx", use_anim=True)])

    def test_43_error_is_kept(self):
        with self.assertRaisesRegex(RuntimeError, "ASCII"):
            self.run_import(legacy(error="ASCII"), modern(exists=False), lambda: self.fail("reset"))

    def test_verification_never_switches_importer(self):
        new = modern()
        with self.assertRaisesRegex(RuntimeError, "broken"):
            self.run_import(legacy(error="broken"), new)
        self.assertEqual(new.calls, [])

    def test_new_importer_when_legacy_is_gone(self):
        self.assertEqual(self.run_import(legacy(exists=False), modern()), "native")


class ArrayTests(unittest.TestCase):
    def test_float32_buffer_becomes_float64(self):
        m = np.eye(4, dtype=np.float32, order="F")
        self.assertEqual(compat.to_array(m).dtype, np.float64)
        np.testing.assert_array_equal(compat.to_array(m), np.eye(4))

    def test_result_is_a_copy(self):
        a = np.zeros(3)
        compat.to_array(a)[0] = 1
        self.assertEqual(a[0], 0)


class PolicyTests(unittest.TestCase):
    def test_tested_release_has_no_note(self):
        self.assertIsNone(compat.version_note((4, 3, 2)))

    def test_notes_state_what_is_known(self):
        self.assertIn("older", compat.version_note((4, 2, 0)))
        for v in ((4, 4, 0), (4, 5, 1), (5, 0, 0), (5, 3, 0)):
            self.assertIn("documentation only", compat.version_note(v))
        self.assertIn("newer", compat.version_note((5, 4, 0)))
        self.assertIn("4.5.1", compat.version_note((4, 5, 1), "4.5.1 LTS"))

    def test_launcher_and_engine_share_the_policy(self):
        self.assertEqual(autorig.TESTED_BLENDER, compat.TESTED_BLENDER)
        for f in ("autorig.py", "engine/worker.py"):
            self.assertNotRegex((ROOT / f).read_text(encoding="utf-8"), r"TESTED_BLENDER\s*=")


class SourceTests(unittest.TestCase):
    """Calls removed or changed after 4.3 must not return to the engine."""
    RULES = {
        "Action.fcurves and id_root were removed in 5.0": r"\.(fcurves|id_root)\b",
        "Bone.select* was removed in 5.0; Bone.hide changed": r"data\.bones\[[^\]]*\]\.(select\w*|hide)\b",
        "use compat.to_array for mathutils values": r"np\.(array|asarray)\([^,()]*(matrix|head_local|tail_local|translation)\w*\)",
        "use compat.import_fbx": r"import_scene\.fbx|wm\.fbx_import",
        "removed in NumPy 2": r"np\.(in1d|row_stack|trapz|float_|NaN|Inf|product|alltrue)\b|\.ptp\((?!\w)",
    }

    def test_engine_sources(self):
        for path in sorted((ROOT / "engine").glob("*.py")):
            if path.name == "compat.py":
                continue
            for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                for why, rule in self.RULES.items():
                    self.assertIsNone(re.search(rule, line), f"{path.name}:{number}: {why}")

    def test_rules_match_the_old_code(self):
        rule = self.RULES["use compat.to_array for mathutils values"]
        for bad in ("np.asarray(o.matrix_world)", "np.array(rig.matrix_world@b.head_local)"):
            self.assertRegex(bad, rule)


if __name__ == "__main__":
    unittest.main()
