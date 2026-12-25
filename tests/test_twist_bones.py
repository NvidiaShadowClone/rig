"""Twist bones share a limb's turn without changing rest or bend poses. No Blender needed."""
import tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from mesh_tools import ROOT, load_glb, edges_of, split_seams, body_islands, pose, widest_crack
import sys
sys.path.insert(0, str(ROOT))
import autorig
from fit import Bone, fit, sampled_surface
from seams import weld
from weights import geometry_weights, verify
from twist import SEGMENTS, extend, split

BEND = {"upper_arm.L": ((0, 1, 0), 40), "forearm.L": ((0, 0, 1), 70), "thigh.R": ((1, 0, 0), -60), "shin.R": ((1, 0, 0), 80)}


def tube():
    """A straight arm along X: clavicle, upper arm, forearm and hand, one unit each, radius 0.2."""
    names = ("clavicle.L", "upper_arm.L", "forearm.L", "hand.L")
    bones = [Bone(n, np.array([i, 0., 0]), np.array([i + 1., 0, 0]), names[i - 1] if i else None, "arm.L")
             for i, n in enumerate(names)]
    x, a = np.meshgrid(np.linspace(0, 4, 161), np.linspace(0, 2 * np.pi, 24, endpoint=False), indexing="ij")
    v = np.stack([x, .2 * np.cos(a), .2 * np.sin(a)], axis=2).reshape(-1, 3)
    w = np.maximum(0, 1 - np.abs(v[:, 0, None] - np.arange(4) - .5))
    w[v[:, 0] < .5] = (1, 0, 0, 0)
    w[v[:, 0] > 3.5] = (0, 0, 0, 1)
    return v, w, bones


def split_all(v, w, bones):
    more = extend(bones)
    wide = np.zeros((len(v), len(more)), w.dtype)
    wide[:, :len(bones)] = w
    return split(wide, v, more), more


def twisted(name, degrees, bones):
    """Turn one tube bone along its axis, with the leaves driven as the constraints drive them."""
    changes = {name: ((1, 0, 0), degrees)}
    present = {b.name for b in bones}
    for limb, source, factor in SEGMENTS:
        leaf = limb + "_twist.L"
        if leaf in present and source + ".L" == name:
            changes[leaf] = ((1, 0, 0), factor * degrees)
    return changes


def radius(p):
    return float(np.linalg.norm(p[:, 1:], axis=1).min() / .2)


class TubeTests(unittest.TestCase):
    def check(self, name):
        v, w, bones = tube()
        before = radius(pose(v, w, bones, twisted(name, 90, bones)))
        tw, tb = split_all(v, w, bones)
        after = radius(pose(v, tw, tb, twisted(name, 90, tb)))
        self.assertLess(before, .72)
        self.assertGreater(after, before + .1)

    def test_wrist_twist_keeps_more_radius(self):
        self.check("hand.L")

    def test_shoulder_twist_keeps_more_radius(self):
        self.check("upper_arm.L")

    def test_fifth_influence_merges_the_smallest_part(self):
        v, w, bones = tube()
        extra = Bone("spine", np.zeros(3), np.ones(3), None, "trunk")
        bones = bones + [extra]
        row = np.array([[.1, .4, .3, .2, 0.], [0, .5, .5, 0, 0], [.1, 0, .6, .1, .2]])
        points = np.array([[1.9, 0, 0], [2., 0, 0], [2.1, 0, 0]])
        out, more = split_all(points, row, bones)
        self.assertTrue(((out > 0).sum(1) <= 4).all())
        np.testing.assert_allclose(out.sum(1), 1)
        names = [b.name for b in more]
        for limb in ("upper_arm", "forearm"):
            both = out[:, names.index(limb + ".L")] + out[:, names.index(limb + "_twist.L")]
            np.testing.assert_allclose(both, row[:, names.index(limb + ".L")])
        # At t=.9 of the upper arm the leaf's share is tiny, so the main bone keeps it all.
        self.assertEqual(out[0, names.index("upper_arm_twist.L")], 0)

    def test_missing_limbs_are_an_error(self):
        with self.assertRaises(ValueError):
            extend([Bone("spine", np.zeros(3), np.ones(3), None, "trunk")])


class MannequinTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        v, t = load_glb(ROOT / "examples" / "mannequin_A.glb")
        cls.bones = fit(v, sampled_surface(v, t))[0]
        cls.v, cls.t, cls.origin = split_seams(v, t, body_islands(v, t, cls.bones))
        joined = weld(cls.v)
        w = geometry_weights(joined.vertices(cls.v), cls.bones, joined.edges(edges_of(cls.t))[0])[0]
        cls.w = joined.expand(w).astype(np.float32)
        cls.tw, cls.tb = split_all(cls.v, cls.w, cls.bones)

    def test_eight_leaves_follow_their_limbs(self):
        self.assertEqual(len(self.tb), len(self.bones) + 8)
        self.assertEqual([b.name for b in self.tb[:len(self.bones)]], [b.name for b in self.bones])
        table = {b.name: b for b in self.tb}
        for b in self.tb[len(self.bones):]:
            parent = table[b.parent]
            self.assertEqual(b.name.replace("_twist", ""), b.parent)
            axis = parent.tail - parent.head
            self.assertLess(np.linalg.norm(np.cross(axis, b.tail - b.head)), 1e-9)
            self.assertGreater(axis @ (b.tail - b.head), 0)
            self.assertFalse(any(c.parent == b.name for c in self.tb))

    def test_weights_stay_valid_and_every_leaf_is_used(self):
        q = verify(self.tw, np.ones(self.tw.shape, bool))
        self.assertFalse(any(q[k] for k in ("nonfinite", "unweighted", "bad_sums", "negative", "excess_influences")), q)
        self.assertTrue((self.tw[:, len(self.bones):].sum(0) > 0).all())

    def test_rest_and_bend_poses_are_unchanged(self):
        height = np.ptp(self.v[:, 2])
        np.testing.assert_allclose(pose(self.v, self.tw, self.tb, {}), self.v, atol=1e-6 * height)
        np.testing.assert_allclose(pose(self.v, self.tw, self.tb, BEND), pose(self.v, self.w, self.bones, BEND), atol=1e-6 * height)

    def test_seams_stay_closed_when_twisted(self):
        self.assertEqual(weld(self.v).mismatch(self.tw), 0)
        table = {b.name: b for b in self.tb}
        axis = table["forearm.L"].tail - table["forearm.L"].head
        posed = pose(self.v, self.tw, self.tb, {"hand.L": (axis, 90), "forearm_twist.L": (axis, 45)})
        self.assertLess(widest_crack(posed, self.origin), 1e-9)


class CommandTests(unittest.TestCase):
    def test_off_by_default(self):
        args = ("blender", "a.glb", "out", ["glb"])
        self.assertNotIn("--twist", autorig.command(*args))
        self.assertEqual(autorig.command(*args) + ["--twist"], autorig.command(*args, twist=True))

    def test_option_reaches_the_job(self):
        with tempfile.TemporaryDirectory() as d:
            exe, model = Path(d) / "blender.exe", Path(d) / "a.glb"
            exe.touch(); model.touch()
            for extra in ([], ["--twist"]):
                argv = ["autorig.py", str(model), "--blender", str(exe), "--output", d] + extra
                with patch.object(sys, "argv", argv), patch.object(autorig, "run_job", return_value=(d, {"status": "PASS"})) as job:
                    self.assertEqual(autorig.main(), 0)
                self.assertEqual(job.call_args.kwargs["twist"], bool(extra))


if __name__ == "__main__":
    unittest.main()
