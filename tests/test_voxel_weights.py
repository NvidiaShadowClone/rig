"""Voxel distance weights: closed and open bodies, close limbs, and a real mannequin. No Blender needed."""
import time, tracemalloc, unittest
from types import SimpleNamespace as Bone
import numpy as np
from mesh_tools import ROOT, load_glb, edges_of, pose
from fit import fit, sampled_surface
from weights import geometry_weights, sanitize, smooth_series, verify
import voxel

POSES = {
    "elbow_L": {"forearm.L": ((0, 0, 1), -90)},
    "shoulders_down": {"upper_arm.L": ((0, 1, 0), 60), "upper_arm.R": ((0, 1, 0), -60)},
    "shoulders_up": {"upper_arm.L": ((0, 1, 0), -45), "upper_arm.R": ((0, 1, 0), 45)},
    "squat": {"thigh.L": ((1, 0, 0), -50), "thigh.R": ((1, 0, 0), -50), "shin.L": ((1, 0, 0), 85), "shin.R": ((1, 0, 0), 85)},
    "torso_twist": {"chest": ((0, 0, 1), 35), "spine": ((0, 0, 1), 20)},
    "head_turn": {"head": ((0, 0, 1), 55)},
}


def tube(x, radius=.05, length=1., rings=60, around=24, caps=(True, True)):
    """Vertical tube, optionally open at the bottom or top."""
    a = np.linspace(0, 2 * np.pi, around, endpoint=False)
    z = np.linspace(0, length, rings)
    v = np.stack([np.tile(x + radius * np.cos(a), rings), np.tile(radius * np.sin(a), rings), np.repeat(z, around)], 1)
    i = np.arange((rings - 1) * around).reshape(-1, around)
    j = np.roll(i, -1, 1)
    t = [np.stack([i, j, j + around], -1).reshape(-1, 3), np.stack([i, j + around, i + around], -1).reshape(-1, 3)]
    for end, first in enumerate((0, (rings - 1) * around)):
        if caps[end]:
            ring = first + np.arange(around)
            t.append(np.stack([np.full(around, len(v)), ring, np.roll(ring, -1)], 1))
            v = np.vstack([v, [[x, 0, z[-1] * end]]])
    return v, np.concatenate(t)


def bone(name, x, low, high):
    return Bone(name=name, head=np.array([x, 0, low]), tail=np.array([x, 0, high]))


def finish(raw, geo, mask, e):
    """The three candidates solve() builds from raw voxel weights."""
    base = sanitize(raw, geo, mask)
    return [("voxel", base)] + [("voxel_smooth_%d" % k, w) for k, w in smooth_series(base, e, mask, geo)]


def stretch(v, e, w, bones):
    old = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1)
    out = {}
    for name, changes in POSES.items():
        p = pose(v, w, bones, changes)
        r = np.linalg.norm(p[e[:, 0]] - p[e[:, 1]], axis=1) / old
        out[name] = [float(k) for k in (np.percentile(r, 99), r.max(), np.percentile(r, 1))]
    return out


class VoxelTests(unittest.TestCase):
    def test_close_parallel_limbs_do_not_bleed(self):
        a, ta = tube(0.)
        b, tb = tube(.13)  # 30 mm between the surfaces, 100 mm thick limbs
        v, t = np.vstack([a, b]), np.vstack([ta, tb + len(a)])
        w, info = voxel.voxel_weights(v, t, [bone("a", 0, .05, .95), bone("b", .13, .05, .95)])
        self.assertEqual(info["unreached_vertices"], 0)
        self.assertEqual(w[:len(a), 1].max(), 0)
        self.assertEqual(w[len(a):, 0].max(), 0)

    def test_distance_goes_round_a_gap(self):
        # Two legs joined by a block at the top: the feet are far apart through the body.
        a, ta = tube(0.); b, tb = tube(.13)
        c, tc = tube(.065, radius=.14, length=.2)
        v = np.vstack([a, b, c + [0, 0, .9]])
        t = np.vstack([ta, tb + len(a), tc + len(a) + len(b)])
        w, _ = voxel.voxel_weights(v, t, [bone("a", 0, .05, .9), bone("b", .13, .05, .9)])
        feet = np.flatnonzero(a[:, 2] < .4)
        self.assertLess(w[feet, 1].max(), .01)
        straight = np.hypot(a[feet, 0] - .13, a[feet, 1]).min()
        self.assertLess(straight, .09)  # the other bone really is close in a straight line

    def test_open_neck_matches_closed_neck(self):
        closed, tc = tube(0.); opened, to = tube(0., caps=(True, False))
        bones = [bone("low", 0, .05, .5), bone("high", 0, .5, .95)]
        whole, info = voxel.voxel_weights(closed, tc, bones)
        w, hole = voxel.voxel_weights(opened, to, bones)
        self.assertEqual((info["holes_capped"], hole["holes_capped"]), (0, 1))
        self.assertGreater(hole["interior_voxels"], .95 * info["interior_voxels"])
        np.testing.assert_allclose(w, whole[:len(w)], atol=.02)

    def test_weights_are_smooth_along_a_limb(self):
        v, t = tube(0.)
        w, _ = voxel.voxel_weights(v, t, [bone("low", 0, .05, .5), bone("high", 0, .5, .95)])
        line = w[:60 * 24].reshape(60, 24, 2).mean(1)[:, 1]
        self.assertLess(line[5], .01); self.assertGreater(line[-6], .99)
        self.assertGreater(np.diff(line).min(), -1e-3)
        self.assertLess(np.abs(np.diff(line)).max(), .25)

    def test_bulky_body_uses_larger_voxels(self):
        v, t = tube(0., radius=.35)
        tracemalloc.start()
        w, info = voxel.voxel_weights(v, t, [bone("low", 0, .05, .5), bone("high", 0, .5, .95)])
        peak = tracemalloc.get_traced_memory()[1] / 2**20
        tracemalloc.stop()
        self.assertLess(info["resolution"], 160)
        self.assertLess(peak, 300)
        self.assertEqual(info["unreached_vertices"], 0)

    def test_flat_sheet_is_rejected(self):
        v = np.array([[0., 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]])
        with self.assertRaises(voxel.VoxelError):
            voxel.voxel_weights(v, np.array([[0, 1, 2], [0, 2, 3]]), [bone("a", .5, .1, .9)])

    def test_island_without_a_bone_is_left_for_the_fallback(self):
        a, ta = tube(0.); b, tb = tube(.5)
        w, info = voxel.voxel_weights(np.vstack([a, b]), np.vstack([ta, tb + len(a)]), [bone("a", 0, .05, .95)])
        self.assertEqual(info["unreached_vertices"], len(b))
        self.assertEqual(w[len(a):].max(), 0)

    def test_bone_outside_the_body_is_reported(self):
        v, t = tube(0.)
        bones = [bone(n, 0, k, k + .2) for n, k in (("a", .05), ("b", .3), ("c", .6))] + [bone("lost", 3., .1, .9)]
        w, info = voxel.voxel_weights(v, t, bones)
        self.assertEqual(info["bones_without_voxels"], ["lost"])
        self.assertEqual(w[:, 3].max(), 0)


class MannequinTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.v, cls.t = load_glb(ROOT / "examples" / "mannequin_T.glb")
        cls.bones = fit(cls.v, sampled_surface(cls.v, cls.t))[0]
        cls.e = edges_of(cls.t)
        cls.geo, cls.mask, _ = geometry_weights(cls.v, cls.bones, cls.e)
        start = time.perf_counter()
        cls.raw, cls.info = voxel.voxel_weights(cls.v, cls.t, cls.bones)
        cls.seconds = time.perf_counter() - start

    def test_candidates_pass_the_existing_weight_checks(self):
        self.assertEqual(self.info["bones_without_voxels"], [])
        for name, w in finish(self.raw, self.geo, self.mask, self.e):
            q = verify(w, self.mask)
            for k in ("nonfinite", "unweighted", "bad_sums", "negative", "excess_influences", "outside_local_mask"):
                self.assertEqual(q[k], 0, (name, k))

    def test_pose_stretch_stays_inside_the_strict_limits(self):
        rows = [("geometry", self.geo)] + [("geometry_smooth_%d" % k, w) for k, w in smooth_series(self.geo, self.e, self.mask, self.geo)]
        for name, w in rows + finish(self.raw, self.geo, self.mask, self.e):
            result = stretch(self.v, self.e, w, self.bones)
            print("%-19s" % name, "  ".join("%s p99 %.2f max %.2f" % (k, r[0], r[1]) for k, r in result.items()))
            if name == "voxel_smooth_18":
                for k, (p99, peak, p01) in result.items():
                    self.assertLessEqual(p99, 2.2, k); self.assertLessEqual(peak, 8, k); self.assertGreaterEqual(p01, .25, k)

    def test_open_neck_mannequin(self):
        # Remove every triangle above the middle of the neck.
        neck = next(b for b in self.bones if b.name == "neck")
        cut = (neck.head[2] + neck.tail[2]) / 2
        keep = (self.v[self.t][:, :, 2] < cut).all(1)
        used = np.unique(self.t[keep])
        lookup = np.zeros(len(self.v), int); lookup[used] = np.arange(len(used))
        w, info = voxel.voxel_weights(self.v[used], lookup[self.t[keep]], self.bones)
        self.assertGreaterEqual(info["holes_capped"], 1)
        self.assertLess(info["unreached_vertices"], .01 * len(used))
        low = self.v[used][:, 2] < neck.head[2] - .1
        self.assertGreater((w[low].argmax(1) == self.raw[used][low].argmax(1)).mean(), .97)

    def test_time_and_memory(self):
        tracemalloc.start()
        voxel.voxel_weights(self.v, self.t, self.bones)
        peak = tracemalloc.get_traced_memory()[1] / 2**20
        tracemalloc.stop()
        print("%d vertices, %d bones, %s: %.1f s, %.0f MB peak" % (len(self.v), len(self.bones), self.info, self.seconds, peak))
        self.assertLess(peak, 300)
        self.assertLess(self.seconds, 30)  # target is 10 s; CI machines vary


if __name__ == "__main__":
    unittest.main()
