"""Clothing must follow the limb it covers, not the nearest one. No Blender needed."""
import sys, time, unittest
from collections import namedtuple
import numpy as np
from mesh_tools import ROOT, load_glb, edges_of
import layers
from fit import fit, sampled_surface, FitError
from seams import weld
from weights import geometry_weights, verify

Bone = namedtuple("Bone", "name head tail region")
CLEAN = ("nonfinite", "unweighted", "bad_sums", "negative", "excess_influences", "outside_local_mask")


def tube(x, radius, z0=0., z1=1., rings=41, sides=32, inside_out=False):
    """Open vertical cylinder with outward normals."""
    a = np.arange(sides) * 2 * np.pi / sides
    z = np.linspace(z0, z1, rings)
    r = np.broadcast_to(radius, rings)
    v = np.stack((x + r[:, None] * np.cos(a), r[:, None] * np.sin(a), np.repeat(z[:, None], sides, 1)), -1).reshape(-1, 3)
    i, j = (k.ravel() for k in np.meshgrid(np.arange(rings - 1), np.arange(sides), indexing="ij"))
    p, q = i * sides + j, i * sides + (j + 1) % sides
    t = np.concatenate((np.stack((p, q, q + sides), 1), np.stack((p, q + sides, p + sides), 1)))
    return v, t[:, ::-1] if inside_out else t


def join(*parts):
    first = np.cumsum([0] + [len(v) for v, _ in parts])
    return np.concatenate([v for v, _ in parts]), np.concatenate([t + n for (_, t), n in zip(parts, first)])


def bone(name, x, z0, z1, region):
    return Bone(name, np.array([x, 0, z0]), np.array([x, 0, z1]), region)


def legs():
    """Two legs 0.02 apart; each one has a thigh and a shin."""
    v, t = join(tube(-.07, .06), tube(.07, .06))
    knee = np.clip((v[:, 2] - .4) / .2, 0, 1)
    w = np.zeros((len(v), 5))
    for side, col in ((v[:, 0] < 0, 1), (v[:, 0] > 0, 3)):
        w[side, col], w[side, col + 1] = knee[side], 1 - knee[side]
    bones = [bone("pelvis", 0, 1., 1.1, "trunk")] + [bone(n + s, x, *z, "leg." + s) for s, x in (("R", -.07), ("L", .07))
             for n, z in (("thigh.", (1., .5)), ("shin.", (.5, 0.)))]
    return v, t, w, bones


def dress(body, layer, height=1.):
    bv, bt, bw, bones = body
    return layers.transfer(bv, bt, bw, *layer, bones, edges_of(layer[1]), height)


class LayerTests(unittest.TestCase):
    def check(self, w, mask, info):
        q = verify(w, mask)
        self.assertEqual({k: q[k] for k in CLEAN}, dict.fromkeys(CLEAN, 0))
        self.assertEqual(info["confident"] + info["filled"] + info["fallback"], info["vertices"])

    def test_closest_point_is_exact(self):
        g = np.random.default_rng(1)
        v = g.random((900, 3)); t = g.integers(0, 900, (700, 3)); t[:350] = np.arange(1050).reshape(-1, 3) % 900
        t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]
        p = g.random((400, 3)) * 1.4 - .2
        face, bary, d = layers.closest(p, v, t)
        q, f = (k.ravel() for k in np.meshgrid(np.arange(len(p)), np.arange(len(t)), indexing="ij"))
        brute = np.sqrt(layers.on_triangles(p[q], *(v[t[f, k]] for k in range(3)))[0].reshape(len(p), -1).min(1))
        np.testing.assert_allclose(d, brute, atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(p - (v[t[face]] * bary[:, :, None]).sum(1), axis=1), d, atol=1e-9)

    def test_point_triangle_distance(self):
        p = np.array([[.2, .2, 3.], [-1, -1, 0], [.5, -2, 0], [1, 1, 0]])
        a, b, c = (np.tile(k, (4, 1)) for k in ([0., 0, 0], [1., 0, 0], [0., 1, 0]))
        d, bary = layers.on_triangles(p, a, b, c)
        np.testing.assert_allclose(d, [9, 2, 4, .5])
        np.testing.assert_allclose(bary, [[.6, .2, .2], [1, 0, 0], [.5, .5, 0], [0, .5, .5]], atol=1e-12)

    def test_nearest_vertices_match_brute_force(self):
        g = np.random.default_rng(2); p, v = g.random((300, 3)), g.random((2000, 3))
        ix, d = layers.nearest(p, v, 4)
        full = np.linalg.norm(p[:, None] - v, axis=2)
        np.testing.assert_allclose(d, np.sort(full, 1)[:, :4], atol=1e-12)
        np.testing.assert_allclose(np.take_along_axis(full, ix, 1), d, atol=1e-12)

    def trousers(self, **kw):
        body = legs()
        for x, own, other in ((-.07, slice(1, 3), slice(3, 5)), (.07, slice(3, 5), slice(1, 3))):
            layer = tube(x, .072, .1, .9, 60, 40, **kw)
            old = layers.nearest_weights(layer[0], body[0], body[2], 1.)
            self.assertGreater(old[:, other].sum(1).max(), .5, "the old method must fail here")
            w, mask, info = dress(body, layer)
            self.check(w, mask, info)
            self.assertLess(w[:, other].sum(1).max(), 1e-6)
            self.assertGreater(info["filled"], 0)
            self.assertEqual(info["fallback"], 0)
            knee = np.clip((layer[0][:, 2] - .4) / .2, 0, 1)
            self.assertLess(abs(w[:, own.start] - knee).max(), .12)

    def test_inner_thigh_does_not_take_the_other_leg(self):
        self.trousers()

    def test_inside_out_trousers_give_the_same_result(self):
        self.trousers(inside_out=True)

    def test_lining_follows_the_limb_it_faces(self):
        body = legs()
        v, t = join(tube(-.07, .068, .1, .9, 60, 40), tube(-.07, .065, .1, .9, 60, 40, inside_out=True))
        rim = np.arange(40); nxt = (rim + 1) % 40; inner = 2400
        for base, turn in ((0, 1), (2360, -1)):   # close both hems, so it is one component
            a, b = rim + base, nxt + base
            t = np.concatenate((t, np.stack((a, a + inner, b), 1)[:, ::turn], np.stack((b, a + inner, b + inner), 1)[:, ::turn]))
        w, mask, info = dress(body, (v, t))
        self.check(w, mask, info)
        self.assertEqual(info["components"], 1)
        self.assertGreater(info["flipped"], 2000)
        self.assertLess(w[:, 3:].sum(1).max(), 1e-6)

    def test_sleeve_near_the_torso_follows_the_arm(self):
        v, t = join(tube(0, .12, sides=64), tube(.16, .03, .2, .9))
        arm = np.arange(len(v)) >= 41 * 64
        bend = np.clip((v[:, 2] - .45) / .2, 0, 1)
        w = np.stack((~arm, arm * bend, arm * (1 - bend)), 1).astype(float)
        bones = [bone("pelvis", 0, 0, 1, "trunk"), bone("upper_arm.L", .16, .9, .55, "arm.L"), bone("forearm.L", .16, .55, .2, "arm.L")]
        layer = tube(.16, .038, .25, .85, 50, 32)
        self.assertGreater(layers.nearest_weights(layer[0], v, w, 1.)[:, 0].max(), .5, "the old method must fail here")
        got, mask, info = dress((v, t, w, bones), layer)
        self.check(got, mask, info)
        self.assertLess(got[:, 0].max(), 1e-6)
        self.assertLess(abs(got[:, 1] - np.clip((layer[0][:, 2] - .45) / .2, 0, 1)).max(), .12)

    def test_disconnected_button_uses_the_fallback(self):
        body = legs()
        shirt = tube(-.07, .065, .1, .9, 40, 32)
        a = np.arange(8) * np.pi / 4
        button = np.stack((np.full(8, -.23), .01 * np.cos(a), .7 + .01 * np.sin(a)), 1)   # 0.1 from the leg
        fan = np.stack((np.zeros(6, int), np.arange(1, 7), np.arange(2, 8)), 1)
        w, mask, info = dress(body, join(shirt, (button, fan)))
        self.check(w, mask, info)
        self.assertEqual((info["components"], info["fallback"]), (2, 8))
        self.assertLess(w[-8:, 3:].max(), 1e-6)
        near, _, info = dress(body, join(shirt, (button + [.09, 0, 0], fan)))   # 0.01 from the leg
        self.assertEqual(info["fallback"], 0)
        np.testing.assert_allclose(near[-8:, 1], 1, atol=1e-6)

    def test_flared_ring_is_filled_smoothly(self):
        z = np.linspace(.1, .9, 60)
        flare = .065 + .1 * np.exp(-((z - .5) / .08) ** 2)
        bv, bt, bw, bones = legs()
        body = bv[:1312], bt[:2560], bw[:1312], bones   # one leg, so the flare touches nothing else
        w, mask, info = dress(body, tube(-.07, flare, .1, .9, 60, 40))
        self.check(w, mask, info)
        self.assertGreater(info["filled"], 200)
        rows = w[:, 1].reshape(60, 40)
        self.assertGreater(np.diff(rows, axis=0).min(), -.01)
        self.assertLess(np.diff(rows, axis=0).max(), .15)

    def test_layer_far_from_the_body_is_rejected(self):
        v, t = tube(-.07, .065)
        with self.assertRaisesRegex(FitError, "too many vertices far from the body"):
            dress(legs(), (v + [0, .5, 0], t))

    def test_scale_does_not_matter(self):
        v, t, w, bones = legs()
        layer = tube(-.07, .072, .1, .9)
        small, _, _ = dress((v, t, w, bones), layer)
        big, _, info = dress((v * 170, t, w, bones), (layer[0] * 170, layer[1]), 170.)
        np.testing.assert_allclose(big, small, atol=1e-3)

    def test_loose_vertices_and_edges_get_valid_weights(self):
        v = np.array([[-.135, 0, .5], [-.14, 0, .6], [-.14, 0, .7]])
        bv, bt, bw, bones = legs()
        w, mask, info = layers.transfer(bv, bt, bw, v, np.empty((0, 3), int), bones, np.array([[0, 1]]), 1.)
        self.check(w, mask, info)
        self.assertLess(w[:, 3:].max(), 1e-6)

    def test_layer_identical_to_the_body_copies_its_weights(self):
        v, t = load_glb(ROOT / "examples" / "mannequin_T.glb")
        bones = fit(v, sampled_surface(v, t))[0]
        joined = weld(v)
        sv, st = joined.vertices(v), joined.inverse[t]
        w, _, _ = geometry_weights(sv, bones, edges_of(st))
        got, mask, info = layers.transfer(sv, st, w, sv, st, bones, edges_of(st), np.ptp(v[:, 2]))
        self.check(got, mask, info)
        self.assertEqual(info["confident"], len(sv))
        np.testing.assert_allclose(got, w, atol=1e-6)

    def test_hundred_thousand_vertices(self):
        z = np.linspace(.1, .9, 400)
        layer = tube(-.07, .065 + .06 * np.sin(z * 9) ** 2, .1, .9, 400, 250)
        start = time.time()
        w, mask, info = dress(legs(), layer)
        print("100k layer vertices: %.1f s, %s" % (time.time() - start, info), file=sys.stderr)
        self.check(w, mask, info)
        self.assertGreater(info["filled"], 10000)
        self.assertLess(w[:, 3:].sum(1).max(), 1e-6)


if __name__ == "__main__":
    unittest.main()
