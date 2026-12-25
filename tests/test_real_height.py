"""Measured height, real-world scaling and ground placement. No Blender needed."""
import argparse, sys, unittest
from pathlib import Path
import numpy as np
from mesh_tools import ROOT, load_glb, edges_of, lowered_arms
sys.path.insert(0, str(ROOT))
import adaptive, autorig, placement, relaxed
from fit import Bone, FitError, fit, sampled_surface
from hands import extend_hands
from markers import construct, from_bones
from weights import geometry_weights, smooth_series

SCALES = (.01, 1., 100.)


def solved(v, t):
    bones, notes = fit(v, sampled_surface(v, t))
    e = edges_of(t)
    w, mask, _ = geometry_weights(v, bones, e)
    return bones, notes, w, list(smooth_series(w, e, mask, w))[-1][1]


def joints(bones):
    return np.array([p for b in bones for p in (b.head, b.tail)])


class ScaleTests(unittest.TestCase):
    """Nothing in the solver may depend on the size of the model."""

    def test_fit_and_weights_match_at_every_size(self):
        v, t = load_glb(ROOT / "examples" / "mannequin_T.glb")
        base = solved(v, t)
        for scale in SCALES:
            with self.subTest(scale=scale):
                bones, notes, w, smooth = solved(v * scale, t)
                self.assertAlmostEqual(notes["height"] / scale, base[1]["height"], places=9)
                np.testing.assert_allclose(joints(bones) / scale, joints(base[0]), atol=1e-9)
                np.testing.assert_allclose(w, base[2], atol=1e-5)
                np.testing.assert_allclose(smooth, base[3], atol=1e-5)

    def test_lowered_arm_path_matches_at_every_size(self):
        v, t = load_glb(ROOT / "examples" / "mannequin_A.glb")
        bones, _, w, _ = solved(v, t)
        v, e = lowered_arms(v, w, bones), edges_of(t)
        results = []
        for scale in SCALES:
            info = adaptive.measure(v * scale)
            self.assertIsNotNone(info)
            bones, _, unit = adaptive.fit(info, v * scale, True)
            results.append((joints(bones) / scale, relaxed.weights(info[1], unit, info[0], e)[0]))
        for points, w in results:
            np.testing.assert_allclose(points, results[1][0], atol=1e-9)
            np.testing.assert_allclose(w, results[1][1], atol=1e-6)

    def test_fingers_are_found_at_every_size(self):
        v, t = load_glb(ROOT / "examples" / "mannequin_fingers.glb")
        results = []
        for scale in SCALES:
            bones, notes = fit(v * scale, sampled_surface(v * scale, t))
            bones = extend_hands(v * scale, t, bones, notes, "required")
            self.assertEqual(len(bones), 51)
            results.append(joints(bones) / scale)
        for points in results:
            np.testing.assert_allclose(points, results[1], atol=1e-6)


class PlacementTests(unittest.TestCase):
    def setUp(self):
        v, t = load_glb(ROOT / "examples" / "mannequin_T.glb")
        self.v = v * 100 + [30., -20., 45.]
        self.bones, self.notes = fit(self.v, sampled_surface(self.v, t))

    def test_measure(self):
        body = np.array([[2., 3, 1], [4, 5, 3]])
        got = placement.measure(body)
        self.assertEqual((got["height"], got["lowest_point"], got["center_offset"]), (2., 1., 5.))
        shoes = np.array([[2., 3, .9]])
        got = placement.measure(body, [body, shoes])
        self.assertEqual((got["height"], got["lowest_point"]), (2., .9))

    def test_height_and_ground_are_exact(self):
        shoes = self.v[:50] - [0, 0, 200.]
        m = placement.solve_matrix(placement.measure(self.v, [self.v, shoes]), 1.8, True)
        body, other = placement.apply(m, self.v), placement.apply(m, shoes)
        got = placement.measure(body, [body, other])
        self.assertAlmostEqual(got["height"], 1.8, places=12)
        self.assertAlmostEqual(got["lowest_point"], 0, places=12)
        self.assertAlmostEqual(got["center_offset"], 0, places=12)
        scale = 1.8 / np.ptp(self.v[:, 2])
        np.testing.assert_allclose(other[0] - body[0], (shoes[0] - self.v[0]) * scale, atol=1e-12)

    def test_each_option_works_alone(self):
        stats = placement.measure(self.v)
        only_height = placement.solve_matrix(stats, 1.8, False)
        np.testing.assert_array_equal(only_height[:3, 3], 0)
        only_ground = placement.apply(placement.solve_matrix(stats, None, True), self.v)
        self.assertAlmostEqual(np.ptp(only_ground[:, 2]), stats["height"], places=9)
        self.assertAlmostEqual(only_ground[:, 2].min(), 0, places=9)
        np.testing.assert_array_equal(placement.solve_matrix(stats, None, False), np.eye(4))

    def test_markers_and_bones_follow_the_mesh(self):
        m = placement.solve_matrix(placement.measure(self.v), 1.8, True)
        before = joints(self.bones).copy()
        moved = placement.move_bones(m, self.bones)
        np.testing.assert_array_equal(joints(self.bones), before)
        points = {k: placement.apply(m, p) for k, p in from_bones(self.bones).items()}
        refit, notes = construct(points, placement.apply(m, self.v))
        self.assertAlmostEqual(notes["height"], 1.8, places=12)
        by_name = {b.name: b for b in moved}
        for b in refit:
            np.testing.assert_allclose(b.head, by_name[b.name].head, atol=1e-12)
            np.testing.assert_allclose(b.tail, by_name[b.name].tail, atol=1e-12)

    def test_fit_notes_use_the_new_coordinates(self):
        m = placement.solve_matrix(placement.measure(self.v), 1.8, True)
        side = {"side": "L", "wrist": self.v[0].tolist(), "knuckle_center": self.v[1].tolist(), "track_start_end": [[10., 20.]]}
        notes = placement.move_notes(m, dict(self.notes, hands={"sides": [side]}))
        self.assertAlmostEqual(notes["height"], 1.8, places=12)
        got = notes["hands"]["sides"][0]
        np.testing.assert_allclose(got["wrist"], placement.apply(m, self.v[0]))
        np.testing.assert_allclose(got["track_start_end"], np.array([[10., 20.]]) * m[0, 0])
        self.assertEqual(side["wrist"], self.v[0].tolist())

    def test_warning_only_outside_the_usual_range(self):
        for height in (.3, 1.8, 4.):
            self.assertIsNone(placement.warning(height))
        for height in (.018, .29, 4.1, 180.):
            self.assertIn("--height", placement.warning(height))
            self.assertNotIn("--height", placement.warning(height, rigged=True))


class OptionTests(unittest.TestCase):
    BAD = ("0", "-1", "nan", "inf", "100.1", "tall")

    def test_nonsense_heights_are_rejected(self):
        for text in self.BAD:
            with self.subTest(text=text):
                with self.assertRaises(FitError):
                    placement.check_height(text)
                with self.assertRaises(argparse.ArgumentTypeError):
                    autorig.height_metres(text)
        for text in ("0.01", "1.8", "100"):
            self.assertEqual(placement.check_height(text), autorig.height_metres(text))
        self.assertIsNone(placement.check_height(None))

    def test_rigged_inputs_are_refused_only_when_asked(self):
        placement.refuse_rigged(None, False)
        for height, ground in ((1.8, False), (None, True)):
            with self.assertRaisesRegex(FitError, "already has a skeleton"):
                placement.refuse_rigged(height, ground)

    def test_command_is_unchanged_unless_turned_on(self):
        plain = autorig.command("blender", Path("a.glb"), Path("out"), ["glb"])
        self.assertFalse({"--height", "--ground"} & set(plain))
        full = autorig.command("blender", Path("a.glb"), Path("out"), ["glb"], height=1.8, ground=True)
        self.assertEqual(full, plain + ["--height", "1.8", "--ground"])


if __name__ == "__main__":
    unittest.main()
