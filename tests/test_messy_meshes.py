"""Floating specks must not move the skeleton, and rejections must be explained. No Blender needed."""
import sys, time, unittest
import numpy as np
from mesh_tools import ROOT, load_glb, edges_of
from fit import FitError, fit, sampled_surface
sys.path.insert(0, str(ROOT))
import prepare
from engine import reasons

EXAMPLES = ("mannequin_T.glb", "mannequin_A.glb", "mannequin_fingers.glb", "mannequin_layer.glb")


def ball(centre, radius, n=8):
    """A small closed sphere."""
    u, w = np.meshgrid(np.arange(n), np.arange(1, n))
    a, b = 2 * np.pi * u.ravel() / n, np.pi * w.ravel() / n
    v = np.stack([np.cos(a) * np.sin(b), np.sin(a) * np.sin(b), np.cos(b)], axis=1)
    v = np.concatenate([v, [[0, 0, 1], [0, 0, -1]]])
    t = []
    for i in range(n):
        j = (i + 1) % n
        t += [(len(v) - 2, i, j), (len(v) - 1, (n - 2) * n + j, (n - 2) * n + i)]
        for k in range(n - 2):
            p, q = k * n + i, k * n + j
            t += [(p, p + n, q), (q, p + n, q + n)]
    return v * radius + centre, np.array(t)


def box(centre, size):
    v = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)]) * size + centre
    t = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    return v, np.array(t)


def joined(*parts):
    offsets = np.cumsum([0] + [len(v) for v, _ in parts])
    return np.concatenate([v for v, _ in parts]), np.concatenate([t + o for (_, t), o in zip(parts, offsets)])


def debris(v, t):
    return prepare.debris(v, edges_of(t), t)


def with_specks(v, t, count=30):
    rng = np.random.default_rng(3)
    H = np.ptp(v[:, 2])
    middle = (v.min(0) + v.max(0)) / 2
    away = rng.normal(size=(count, 3))
    away /= np.linalg.norm(away, axis=1)[:, None]
    specks = [ball(middle + d * H * rng.uniform(1.5, 4), H * .003, 5) for d in away]
    return joined(*specks[:10], (v, t), *specks[10:]), 10 * len(specks[0][0])


class DebrisTests(unittest.TestCase):
    def test_examples_have_no_debris(self):
        for name in EXAMPLES:
            self.assertIsNone(debris(*load_glb(ROOT / "examples" / name)), name)

    def test_thirty_specks_do_not_move_the_skeleton(self):
        v, t = load_glb(ROOT / "examples" / "mannequin_T.glb")
        clean, notes = fit(v, sampled_surface(v, t))
        (mv, mt), start = with_specks(v, t)
        with self.assertRaises(FitError):
            fit(mv, sampled_surface(mv, mt))
        found = debris(mv, mt)
        self.assertEqual(found.count, 30)
        expected = np.ones(len(mv), bool)
        expected[start:start + len(v)] = False
        np.testing.assert_array_equal(found.mask, expected)
        kv, kt = mv[~found.mask], mt[~found.mask[mt].any(axis=1)] - start
        bones, kept = fit(kv, sampled_surface(kv, kt))
        self.assertEqual(kept["height"], notes["height"])
        for a, b in zip(clean, bones):
            np.testing.assert_array_equal(a.head, b.head)
            np.testing.assert_array_equal(a.tail, b.tail)

    def test_specks_are_found_at_any_scale_and_position(self):
        v, t = load_glb(ROOT / "examples" / "mannequin_A.glb")
        (mv, mt), _ = with_specks(v, t)
        for scale, shift in ((.01, 0.), (100., -5000.)):
            self.assertEqual(debris(mv * scale + shift, mt).count, 30)

    def test_eyes_buckle_and_button_are_kept(self):
        v, t = load_glb(ROOT / "examples" / "mannequin_T.glb")
        H, top = np.ptp(v[:, 2]), v[:, 2].max()
        front = lambda z, x=0.: np.array([x, v[(np.abs(v[:, 2] - z) < .03 * H) & (np.abs(v[:, 0] - x) < .1 * H), 1].min() - .004 * H, z])
        parts = [ball(front(top - .06 * H, x * H), .004 * H) for x in (-.02, .02)]
        parts += [box(front(top - .45 * H), .008 * H), ball(front(top - .3 * H), .002 * H)]
        self.assertIsNone(debris(*joined((v, t), *parts)))

    def test_buckle_on_a_large_flat_triangle_is_kept(self):
        # Every body vertex is far away here, but the surface is not.
        body = box([0, 0, 1.], [.6, .3, 2.])
        self.assertIsNone(debris(*joined(body, box([.1, -.155, 1.1], .01))))

    def test_chain_of_tiny_links_hanging_from_the_body_is_kept(self):
        body = box([0, 0, 1.], [.6, .3, 2.])
        links = [ball([.32 + .03 * i, 0, 1.], .008) for i in range(12)]
        self.assertIsNone(debris(*joined(body, *links)))

    def test_two_large_parts_are_untouched(self):
        self.assertIsNone(debris(*joined(box([0, 0, 1.], [.6, .3, 2.]), box([5, 0, 1.], [.6, .3, 2.]))))

    def test_larger_distant_part_is_kept(self):
        # A floating hat or weapon is far away but not tiny.
        self.assertIsNone(debris(*joined(box([0, 0, 1.], [.6, .3, 2.]), box([2, 0, 1.], .1))))

    def test_mostly_scattered_mesh_is_left_alone(self):
        rng = np.random.default_rng(1)
        parts = [box(p, .02) for p in rng.uniform(-9, 9, (400, 3))]
        self.assertIsNone(debris(*joined(box([0, 0, 1.], [.6, .3, 2.]), *parts)))

    def test_seam_copies_belong_to_one_part(self):
        v, t = load_glb(ROOT / "examples" / "mannequin_T.glb")
        self.assertIsNone(debris(v[t.ravel()], np.arange(t.size).reshape(-1, 3)))

    def test_loose_distant_vertex_is_debris(self):
        v, t = box([0, 0, 1.], [.6, .3, 2.])
        found = debris(np.concatenate([v, [[40., 0, 0]]]), t)
        np.testing.assert_array_equal(np.flatnonzero(found.mask), [8])

    def test_invalid_input_is_left_to_the_fitter(self):
        v, t = box([0, 0, 1.], [.6, .3, 2.])
        v = np.concatenate([v, [[np.nan, 0, 0]]])
        self.assertIsNone(debris(v, t))
        self.assertIsNone(prepare.debris(v[:0], np.empty((0, 2), int), np.empty((0, 3), int)))

    def test_components_match_a_simple_walk(self):
        rng = np.random.default_rng(5)
        e = rng.integers(0, 400, (330, 2))
        parent = list(range(400))
        def root(i):
            while parent[i] != i: i = parent[i]
            return i
        for a, b in e:
            a, b = sorted((root(a), root(b)))
            parent[b] = a
        np.testing.assert_array_equal(prepare.components(400, e), [root(i) for i in range(400)])

    def test_300k_vertices_take_a_few_seconds(self):
        n = 547
        x, y = np.meshgrid(np.arange(n), np.arange(n))
        v = np.stack([x.ravel() / n, .1 * np.sin(x.ravel() / 40), 2 * y.ravel() / n], axis=1)
        i = (y[:-1, :-1] * n + x[:-1, :-1]).ravel()
        t = np.concatenate([np.stack([i, i + 1, i + n], 1), np.stack([i + 1, i + n + 1, i + n], 1)])
        order = np.random.default_rng(0).permutation(len(v))
        back = np.argsort(order)
        v, t = joined((v[order], back[t]), ball([9, 0, 1], .003))
        e = edges_of(t)
        started = time.perf_counter()
        found = prepare.debris(v, e, t)
        seconds = time.perf_counter() - started
        print(f"{len(v)} vertices, {seconds:.2f} s")
        self.assertEqual(found.count, 1)
        self.assertLess(seconds, 15)


class RigidTests(unittest.TestCase):
    def test_each_speck_follows_its_nearest_bone(self):
        v, t = load_glb(ROOT / "examples" / "mannequin_T.glb")
        bones, notes = fit(v, sampled_surface(v, t))
        table = {b.name: i for i, b in enumerate(bones)}
        head, hand = bones[table["head"]], bones[table["hand.L"]]
        above = ball(head.tail + [0, 0, notes["height"]], .004)
        beside = ball(hand.tail + (hand.tail - hand.head) * 9, .004)
        sv, st = joined(above, beside)
        w = prepare.rigid(sv, edges_of(st), bones)
        n = len(above[0])
        self.assertEqual(w.dtype, np.float32)
        np.testing.assert_array_equal(w[:n].argmax(1), table["head"])
        np.testing.assert_array_equal(w[n:].argmax(1), table["hand.L"])
        np.testing.assert_array_equal(np.sort(w, axis=1)[:, -2:], np.tile([0, 1], (len(w), 1)))


class OpenEdgeTests(unittest.TestCase):
    def test_closed_open_and_seamed(self):
        v, t = box([0, 0, 0], 1.)
        self.assertEqual(prepare.open_edges(v, t), 0)
        self.assertGreater(prepare.open_edges(v, t[:-2]), .1)
        self.assertEqual(prepare.open_edges(v[t.ravel()], np.arange(t.size).reshape(-1, 3)), 0)


class ReasonTests(unittest.TestCase):
    prefix = "No supported upright humanoid orientation passed: "

    def test_messages_the_engine_raises(self):
        for message, code in [
            (self.prefix + "Expected an upright Z-up humanoid with arms extended to the sides", "not_upright"),
            (self.prefix + "Arm not extended: L", "arms_not_found"),
            (self.prefix + "Legs appear fused or insufficiently separated", "limbs_not_separated"),
            (self.prefix + "Base bone containment failed", "bones_outside_mesh"),
            ("Vertex limit for this release is 300,000 across input meshes", "too_dense"),
            ("Separate mesh contains too many vertices far from the body", "floating_parts"),
            ("Existing skeleton detected. Use auto hand detail and remove markers", "already_rigged"),
            ("The skeleton has no skinned mesh.", "unbound_skin"),
            ("Input contains modifiers or shape keys; use an unrigged baked mesh", "unsupported_mesh_data"),
        ]:
            found, advice = reasons.explain(message)
            self.assertEqual(found, code, message)
            self.assertTrue(advice.endswith(".") and len(advice) <= 98, advice)

    def test_raised_messages_still_exist_in_the_engine(self):
        source = "".join(p.read_text(encoding="utf-8").lower() for p in [*(ROOT / "engine").glob("*.py"), ROOT / "autorig.py"] if p.name != "reasons.py")
        for code, terms, _ in reasons.REASONS:
            if code in ("disk_full", "blender_failed"): continue  # Raised by the system.
            for term in terms:
                self.assertIn(term, source, code)

    def test_holes_are_only_blamed_when_measured(self):
        message = "Fitted skeleton has external bone segments"
        self.assertEqual(reasons.explain(message)[0], "bones_outside_mesh")
        self.assertEqual(reasons.explain(message, open_edges=.0001)[0], "bones_outside_mesh")
        self.assertEqual(reasons.explain(message, open_edges=.05)[0], "open_or_hollow_mesh")
        self.assertEqual(reasons.explain(self.prefix + "Arm not extended: L", open_edges=.05)[0], "arms_not_found")

    def test_specific_messages_speak_for_themselves(self):
        message = "Check forearm.L during squat. Adjust joint placement in Advanced."
        self.assertEqual(reasons.explain(message), ("deformation_failed", message))

    def test_unknown_messages_get_no_invented_cause(self):
        for message in ("Something new", "", self.prefix + "Marker outside body bounds: knee.L"):
            self.assertEqual(reasons.explain(message), (None, None))


if __name__ == "__main__":
    unittest.main()
