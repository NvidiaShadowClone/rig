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


if __name__ == "__main__": unittest.main()
