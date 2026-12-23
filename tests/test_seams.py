"""Skin must stay closed where an importer split vertices at UV seams. No Blender needed."""
import unittest
import numpy as np
from mesh_tools import ROOT, load_glb, edges_of, split_seams, body_islands, pose, widest_crack, lowered_arms
import adaptive, relaxed
from fit import fit, sampled_surface
from weights import geometry_weights, smooth_series
from seams import weld, edge_peak

SQUAT = {"thigh.L": ((1, 0, 0), -50), "thigh.R": ((1, 0, 0), -50), "shin.L": ((1, 0, 0), 85), "shin.R": ((1, 0, 0), 85)}
ARMS_UP = {"upper_arm.L": ((0, 1, 0), -45), "upper_arm.R": ((0, 1, 0), 45)}


def fitted(name):
    v, t = load_glb(ROOT / "examples" / name)
    return v, t, fit(v, sampled_surface(v, t))[0]


class SeamTests(unittest.TestCase):
    def test_mesh_without_seams_is_unchanged(self):
        v, t, _ = fitted("mannequin_T.glb")
        e = edges_of(t)[::-1]
        joined = weld(v)
        np.testing.assert_array_equal(joined.vertices(v), v)
        edges, lookup = joined.edges(e)
        np.testing.assert_array_equal(edges[lookup], np.sort(e, axis=1))
        np.testing.assert_array_equal(joined.expand(v), v)

    def test_nearby_but_separate_surfaces_are_not_joined(self):
        v = np.array([[0., 0, 0], [0, 0, 1e-6], [0, 0, 0], [-0., 0, 0]])
        np.testing.assert_array_equal(weld(v).inverse, [0, 1, 0, 0])

    def test_edges_between_seam_copies_are_dropped(self):
        v = np.array([[0., 0, 0], [1, 0, 0], [0, 0, 0]])
        edges, lookup = weld(v).edges(np.array([[0, 1], [1, 2], [0, 2]]))
        np.testing.assert_array_equal(edges, [[0, 1]])
        np.testing.assert_array_equal(lookup, [0, 0, -1])

    def test_peak_keeps_the_worst_seam_copy(self):
        v = np.array([[0., 0, 0], [1, 0, 0], [0, 0, 0]])
        np.testing.assert_array_equal(weld(v).peak(np.array([.2, .5, .9])), [.9, .5])

    def test_split_body_gets_the_same_weights_as_the_whole_body(self):
        v, t, bones = fitted("mannequin_T.glb")
        sv, st, origin = split_seams(v, t, body_islands(v, t, bones))
        self.assertGreater(len(sv), len(v))
        joined = weld(sv)
        self.assertEqual(len(joined.first), len(v))
        w, mask, _ = geometry_weights(joined.vertices(sv), bones, joined.edges(edges_of(st))[0])
        whole, _, _ = geometry_weights(v, bones, edges_of(t))
        np.testing.assert_allclose(joined.expand(w), whole[origin], atol=1e-9)
        for _, smooth in smooth_series(w, joined.edges(edges_of(st))[0], mask, w):
            posed = pose(sv, joined.expand(smooth), bones, SQUAT)
            self.assertLess(widest_crack(posed, origin), 1e-9)

    def test_lowered_arm_body_stays_closed(self):
        v, t, bones = fitted("mannequin_A.glb")
        w, _, _ = geometry_weights(v, bones, edges_of(t))
        v = lowered_arms(v, w, bones)
        info = adaptive.measure(v)
        self.assertIsNotNone(info, "fixture must reach the lowered-arm path")
        bones, _, unit = adaptive.fit(info, v, True)
        sv, st, origin = split_seams(v, t, body_islands(v, t, bones))
        joined = weld(sv)
        chart = info[1][origin]
        w, _, _ = relaxed.weights(joined.vertices(chart), unit, info[0], joined.edges(edges_of(st))[0])
        self.assertLess(widest_crack(pose(sv, joined.expand(w), bones, ARMS_UP), origin), 1e-9)

    def test_triangles_across_a_seam_share_vertices(self):
        v = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]])
        np.testing.assert_array_equal(weld(v).triangles(np.array([[0, 1, 2], [3, 4, 5]])), [[0, 1, 2], [1, 2, 5]])

    def test_edge_peak_covers_both_sides_of_a_seam(self):
        lookup = np.array([0, 1, 0, -1])
        np.testing.assert_array_equal(edge_peak(np.array([1., 2, 3, 9]), lookup, 2), [3, 2])

    def test_mismatch_reports_weights_that_would_open_a_seam(self):
        v = np.array([[0., 0, 0], [1, 0, 0], [0, 0, 0]])
        w = np.array([[1., 0], [0, 1], [.75, .25]])
        self.assertAlmostEqual(weld(v).mismatch(w), .25)
        w[2] = w[0]
        self.assertEqual(weld(v).mismatch(w), 0)


if __name__ == "__main__":
    unittest.main()
