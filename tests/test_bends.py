"""Knees must bend forward and elbows backward. Real fit and control geometry, no Blender."""
import copy, math, unittest
from types import SimpleNamespace as N
from unittest.mock import MagicMock, patch
import numpy as np
from blender_stubs import ROOT, Vector, install
install()
import controls, worker
from markers import from_bones
from mesh_tools import edges_of, load_glb

INSIDE = {"passed": True, "inside_fraction": 1.}


def orient(name, markers=None, matrix=None, check=None):
    v, t = load_glb(ROOT / f"examples/mannequin_{name}.glb")
    body = MagicMock()
    with patch.object(worker, "check_bones_inside", check or (lambda *a: dict(INSIDE))):
        bones, notes, _ = worker.orient_and_fit(body, {body: (v, edges_of(t), t)}, {}, "auto", "body", markers, matrix)
    return bones, notes


def facings(bones, notes):
    rig = N(data=N(bones={b.name: N(head_local=Vector(b.head), tail_local=Vector(b.tail)) for b in bones}))
    front = 1 if notes["front_axis"] == "+Y" else -1
    out = {}
    for kind, side, up, low, *_ in controls.LIMBS:
        normal = controls.chain_geometry(rig, up, low, front, kind, notes["height"])[4]
        out[kind, side] = normal.y * front * (1 if kind == "leg" else -1)
    return out


class BendTests(unittest.TestCase):
    def test_knees_bend_forward_and_elbows_backward(self):
        for name in ("T", "A", "fingers"):
            bones, notes = orient(name)
            for limb, facing in facings(bones, notes).items():
                self.assertGreater(facing, .5, (name, limb))
            table = {b.name: b for b in bones}
            for up, low in (("thigh", "shin"), ("upper_arm", "forearm")):
                for s in "LR":
                    np.testing.assert_array_equal(table[f"{up}.{s}"].tail, table[f"{low}.{s}"].head)
            self.assertFalse(notes.get("unchecked_bends"))

    def test_user_markers_are_kept_and_reported(self):
        bones, _ = orient("T")
        points = from_bones(bones)
        points["knee.L"] = points["knee.L"] + [0, .03, 0]
        for chosen in (points, {"knee.L": points["knee.L"]}):
            again, notes = orient("T", chosen, np.eye(3))
            np.testing.assert_allclose(from_bones(again)["knee.L"], points["knee.L"])
            self.assertEqual(notes["unchecked_bends"], ["knee.L"])

    def test_joints_go_back_when_the_new_place_is_outside(self):
        calls = []
        def check(v, t, bones, h):
            calls.append(copy.deepcopy(bones))
            return dict(INSIDE, passed=len(calls) != 2)
        bones, notes = orient("T", check=check)
        for a, b in zip(bones, calls[0]):
            np.testing.assert_array_equal(a.tail, b.tail)
        self.assertIn("knee.L", notes["unchecked_bends"])

    def test_facing_sign(self):
        self.assertAlmostEqual(controls.facing(Vector((0, -2, 0)), -1, "leg"), 1)
        self.assertAlmostEqual(controls.facing(Vector((0, 2, 0)), -1, "leg"), -1)
        self.assertAlmostEqual(controls.facing(Vector((0, 2, 0)), -1, "arm"), 1)
        self.assertEqual(controls.facing(Vector((0, 0, 0)), -1, "arm"), 0)


class HingeTests(unittest.TestCase):
    def limits(self, x):
        up, low = Vector((0, 0, -1)), Vector((x, 0, -1)).normalized()
        return [math.degrees(a) for a in controls.hinge_limits(up, low, Vector((0, 1, 0)), "leg")]

    def test_straight_limb_ignores_rounding_noise(self):
        # Flexion toward the pole is a negative turn about chord x normal.
        for noise in (1e-9, 0., -1e-9):
            np.testing.assert_allclose(self.limits(noise), [-145, 4], atol=1e-4)

    def test_bent_limb_limits_start_from_the_bind_pose(self):
        np.testing.assert_allclose(self.limits(math.tan(math.radians(10))), [-135, 14], atol=1e-4)


if __name__ == "__main__": unittest.main()
