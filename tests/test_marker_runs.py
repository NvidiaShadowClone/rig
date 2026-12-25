"""How the engine and the marker editor use marker files. No Blender needed."""
import sys, tempfile, unittest
from pathlib import Path
from unittest.mock import MagicMock, patch
import numpy as np
from blender_stubs import ROOT, install
bpy = install()
import markers, marker_editor, relaxed, worker
from fit import FitError, fit, sampled_surface
from markers import from_bones
from mesh_tools import _rotation, edges_of, load_glb

V, T = load_glb(ROOT / "examples/mannequin_T.glb")
H = np.ptp(V[:, 2])


def run(v, points=None, matrix=None):
    body, report = MagicMock(), {}
    with patch.object(worker, "check_bones_inside", lambda *a: {"passed": True}):
        bones, _, _ = worker.orient_and_fit(body, {body: (v, edges_of(T), T)}, report, "auto", "body", points, matrix)
    return bones, np.array(report["orientation"]["rotation_matrix"])


class OrientationTests(unittest.TestCase):
    def test_partial_file_uses_its_saved_rotation(self):
        v = V @ _rotation((0, 0, 1), 45).T
        bones, m = run(v)
        points = {k: m.T @ q for k, q in from_bones(bones).items()}
        del points["waist"]
        np.testing.assert_allclose(run(v, points, m)[1], m)

    def test_hand_placed_markers_do_not_tilt_an_upright_body(self):
        points = from_bones(run(V)[0])
        points["head_top"] = points["head_top"] - [0, .04 * H, 0]
        points["shoulder.L"] = points["shoulder.L"] - [0, .015 * H, 0]
        np.testing.assert_array_equal(run(V, points)[1], np.eye(3))

    def test_other_axes_and_real_turns_still_work(self):
        points = from_bones(run(V)[0])
        side = np.array([[1., 0, 0], [0, 0, 1], [0, -1, 0]])
        np.testing.assert_array_equal(run(V @ side.T, {k: side @ q for k, q in points.items()})[1], side.T)
        turn = _rotation((0, 0, 1), 45)
        m = run(V @ turn.T, {k: turn @ q for k, q in points.items()})[1]
        self.assertLess(np.degrees(np.arccos((np.trace(m @ turn) - 1) / 2)), 3)


class EditorTests(unittest.TestCase):
    def state(self, d, points, vertices, rotation):
        source = Path(d) / "hero.glb"
        source.write_bytes(b"first export")
        marker_editor.STATE.clear()
        marker_editor.STATE.update(source=source, output=Path(d) / "m.json", rotation=rotation, vertices=vertices,
                                   digest=markers.source_digest(source))
        objects = {k: MagicMock(**{"matrix_world.translation": q}) for k, q in points.items()}
        return source, patch.object(marker_editor, "markers", lambda: objects)

    def test_model_changed_while_editing_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            source, placed = self.state(d, from_bones(run(V)[0]), V, np.eye(3))
            with placed:
                marker_editor.write_file()
                (Path(d) / "m.json").unlink()
                source.write_bytes(b"second export")
                with self.assertRaisesRegex(FitError, "changed after"): marker_editor.write_file()
            self.assertFalse((Path(d) / "m.json").exists())

    def test_arms_down_markers_are_saved_with_a_reason(self):
        v = np.array([[x, y, z] for x in (-.2, .2) for y in (-.15, .15) for z in np.linspace(0, 1, 9)])
        points = from_bones(relaxed.landmarks(v, "stylized")[0])
        for rotation in (np.eye(3), None):
            with tempfile.TemporaryDirectory() as d:
                _, placed = self.state(d, points, v, rotation)
                with placed: marker_editor.write_file()
                self.assertTrue((Path(d) / "m.json").exists())
                self.assertIn("away from the body", marker_editor.STATE["problem"])

    def test_good_and_partial_markers_have_no_problem(self):
        points = from_bones(run(V)[0])
        self.assertEqual(markers.problem(points, V, np.eye(3)), "")
        self.assertEqual(markers.problem(points, V), "")
        self.assertEqual(markers.problem({"pelvis": points["pelvis"]}, V), "")

    def open(self, *extra, **model):
        with tempfile.TemporaryDirectory() as d:
            source = Path(d) / "hero.glb"
            source.write_bytes(b"x")
            argv = ["blender", "--", "--input", str(source), "--output", str(Path(d) / "m.json"), *extra]
            marker_editor.STATE.clear()
            bpy.utils.register_class.reset_mock()
            with patch.object(sys, "argv", argv), patch.object(marker_editor, "import_model", **model): marker_editor.main()
        return [c.args[0] for c in bpy.utils.register_class.call_args_list]

    def test_unusable_model_explains_itself(self):
        for model, text in (({"return_value": None}, "existing skeleton"), ({"side_effect": FitError("shape keys")}, "shape keys")):
            self.assertEqual(self.open(**model), [marker_editor.VLZ_PT_error])
            self.assertIn(text, marker_editor.STATE["error"])
            with self.assertRaisesRegex(Exception, text): self.open("--headless-save", **model)


if __name__ == "__main__": unittest.main()
