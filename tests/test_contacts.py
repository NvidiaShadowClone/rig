"""Rest contacts must not hide new collisions. Bounding boxes stand in for Blender's BVH."""
import unittest
from types import SimpleNamespace as N
import numpy as np
from blender_stubs import install
install()
from collisions import audit


def column(x, y, n=60):
    """A tall strip of small triangles."""
    z = np.linspace(0, 1, n)
    v = np.concatenate([np.stack([np.full(n, x + a), np.full(n, y + b), z], 1) for a, b in ((0, 0), (.04, .01))])
    i = np.arange(n - 1)
    return v, np.concatenate([np.stack([i, i + 1, i + n], 1), np.stack([i + 1, i + n + 1, i + n], 1)])


def check(rest_arm, pose_arm, mode="strict"):
    leg, faces = column(0, 0)
    state = {}
    return audit(None, None, None, np.concatenate([faces, faces + len(leg)]), np.repeat([0, 1], len(leg)),
                 [N(region="leg.L"), N(region="arm.L")], -1, lambda _, c: state.update(posed=bool(c)),
                 lambda *_: [("pose", [1])], lambda _: np.concatenate([leg, pose_arm if state["posed"] else rest_arm]), mode)


def arm(low, high):
    """Touches the leg only between two heights."""
    v, _ = column(0, 0)
    v[(v[:, 2] < low) | (v[:, 2] > high), 0] += 1
    return v


class ContactTests(unittest.TestCase):
    def test_contact_in_a_new_place_needs_review(self):
        r = check(arm(.2, .5), arm(.6, .9))
        self.assertEqual(r["flagged_pairs"], 0)
        self.assertEqual(r["status"], "REVIEW")
        self.assertGreater(r["poses"][0]["moved_contacts"]["arm.L | leg.L"], 12)
        self.assertTrue(r["passed"])

    def test_rest_contact_that_stays_or_slides_a_little_is_clear(self):
        self.assertEqual(check(arm(.2, .5), arm(.2, .5))["status"], "CLEAR")
        self.assertEqual(check(arm(.2, .5), arm(.22, .52))["status"], "CLEAR")

    def test_new_collision_without_rest_contact_still_fails(self):
        r = check(arm(2, 3), arm(.6, .9))
        self.assertEqual((r["status"], r["passed"]), ("FLAGGED", False))


if __name__ == "__main__": unittest.main()
