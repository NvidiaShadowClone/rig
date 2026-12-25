"""Rigid and ignored objects: name matching, chosen bones and unchanged shape. No Blender needed."""
import io, sys, tempfile, unittest
from pathlib import Path
from unittest.mock import patch, MagicMock
import numpy as np
from mesh_tools import ROOT, load_glb, edges_of, pose
import parts
from fit import Bone, fit, sampled_surface
from weights import geometry_weights, verify
sys.path.insert(0, str(ROOT))
import autorig

NAMES = ["Body", "Hat", "Sword_L", "Sword_R", "Armor=Left", "Cape[1]"]


def tube(centre, radius, half, rings=9, around=24):
    """A vertical tube of vertices, used as hat, belt or blade."""
    a = np.linspace(0, 2 * np.pi, around, endpoint=False)
    return np.array([[centre[0] + radius[0] * np.cos(t), centre[1] + radius[1] * np.sin(t), centre[2] + z]
                     for z in np.linspace(-half, half, rings) for t in a])


class Matching(unittest.TestCase):
    def test_case_and_wildcards(self):
        self.assertEqual(parts.resolve(NAMES, ["hat", "sword*=HAND.R"], ["cape*"]),
                         ({"Hat": None, "Sword_L": "HAND.R", "Sword_R": "HAND.R"}, ["Cape[1]"]))

    def test_brackets_and_question_marks_are_literal(self):
        self.assertEqual(parts.resolve(NAMES, ["cape[1]"], [])[0], {"Cape[1]": None})
        with self.assertRaises(parts.PartError):
            parts.resolve(NAMES, ["ha?"], [])

    def test_equals_sign_inside_an_object_name(self):
        self.assertEqual(parts.resolve(NAMES, ["armor=left"], [])[0], {"Armor=Left": None})
        self.assertEqual(parts.resolve(NAMES, ["armor=left=chest"], [])[0], {"Armor=Left": "chest"})

    def test_plain_name_beats_wildcard(self):
        treat, _ = parts.resolve(NAMES, ["sword_l=hand.L", "sword*=hand.R"], [])
        self.assertEqual(treat, {"Sword_L": "hand.L", "Sword_R": "hand.R"})

    def test_unknown_object_lists_names(self):
        for rigid, ignore in ((["Helmet"], []), ([], ["Helmet"])):
            with self.assertRaisesRegex(parts.PartError, "Helmet.*Body.*Hat.*Sword_L"):
                parts.resolve(NAMES, rigid, ignore)

    def test_ambiguous_case(self):
        with self.assertRaisesRegex(parts.PartError, "HAT.*Hat.*hat"):
            parts.resolve(["Hat", "hat"], ["HAT"], [])
        self.assertEqual(parts.resolve(["Hat", "hat"], ["hat"], [])[0], {"hat": None})

    def test_contradictions(self):
        with self.assertRaisesRegex(parts.PartError, "two bones"):
            parts.resolve(NAMES, ["Hat=head", "hat=neck"], [])
        with self.assertRaisesRegex(parts.PartError, "both"):
            parts.resolve(NAMES, ["Hat"], ["h*"])

    def test_bone_names(self):
        bones = ["head", "hand.L", "hand.R"]
        self.assertEqual(parts.find_bone("HAND.r", bones), "hand.R")
        with self.assertRaisesRegex(parts.PartError, "tail.*head, hand.L, hand.R"):
            parts.find_bone("tail", bones)
        with self.assertRaisesRegex(parts.PartError, "several"):
            parts.find_bone("hand*", bones)


class Mannequin(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        v, t = load_glb(ROOT / "examples" / "mannequin_T.glb")
        cls.v, cls.bones = v, fit(v, sampled_surface(v, t))[0]
        cls.w = geometry_weights(v, cls.bones, edges_of(t))[0]
        cls.at = {b.name: b for b in cls.bones}
        cls.height = np.ptp(v[:, 2])
        h, top = cls.height, v[:, 2].max()
        head = cls.at["head"].head
        cls.hat = tube((head[0], head[1], top), (.09 * h, .09 * h), .03 * h)
        grip = (cls.at["hand.R"].head + cls.at["hand.R"].tail) / 2
        cls.sword = tube(grip + [0, 0, .25 * h], (.01 * h, .01 * h), .28 * h)
        pelvis = cls.at["pelvis"].head
        ring = v[np.abs(v[:, 2] - pelvis[2]) < .02 * h]
        ring = ring[np.abs(ring[:, 0] - pelvis[0]) < .15 * h]
        cls.belt = tube(pelvis, np.ptp(ring[:, :2], axis=0) * .55, .015 * h)

    def choose(self, points):
        return parts.nearest_bone(points, self.v, self.w, self.bones, self.height)[0]

    def test_chosen_bones(self):
        self.assertEqual(self.choose(self.hat), "head")
        self.assertEqual(self.choose(self.sword), "hand.R")
        self.assertIn(self.choose(self.belt), ("pelvis", "spine"))

    def test_belt_at_every_waist_height(self):
        for z in np.linspace(0, .1, 6) * self.height:
            self.assertIn(self.choose(self.belt + [0, 0, z]), ("pelvis", "spine", "chest"), z)

    def test_far_prop_still_gets_a_bone(self):
        name, gap = parts.nearest_bone(self.hat + [0, 0, 3 * self.height], self.v, self.w, self.bones, self.height)
        self.assertEqual(name, "head")
        self.assertGreater(gap, self.height)

    def test_shape_is_unchanged_under_posing(self):
        names = [b.name for b in self.bones]
        changes = {"upper_arm.R": ((0, 1, 0), 50), "hand.R": ((1, 0, 0), 30), "chest": ((0, 0, 1), 35), "head": ((0, 0, 1), 55)}
        for points in (self.hat, self.sword, self.belt):
            w = parts.rigid_weights(len(points), names.index(self.choose(points)), len(names))
            q = verify(w, w > 0, 1)
            self.assertFalse(any(q[k] for k in ("nonfinite", "unweighted", "bad_sums", "negative", "excess_influences")))
            np.testing.assert_array_equal((w > 0).sum(axis=1), 1)
            np.testing.assert_array_equal(w.sum(axis=1), 1)
            moved = pose(points, w, self.bones, changes)
            gaps = lambda p: np.linalg.norm(p[:, None] - p[None], axis=2)
            np.testing.assert_allclose(gaps(moved), gaps(points), atol=1e-9)
        # The same sword with transferred cloth weights does bend.
        soft = self.w[parts.nearest(self.sword, self.v)[0]]
        self.assertGreater(np.abs(gaps(pose(self.sword, soft, self.bones, changes)) - gaps(self.sword)).max(), .001 * self.height)

    def test_finger_weights_count_for_the_hand(self):
        h = self.at["hand.R"]
        bones = [h, Bone("index.01.R", h.tail, h.tail, "hand.R", "digit.R.1"), Bone("index.02.R", h.tail, h.tail, "index.01.R", "digit.R.1")]
        body = np.array([[0., 0, 0], [0, 0, 1]])
        w = np.array([[.2, .3, .5], [1., 0, 0]])
        self.assertEqual(parts.nearest_bone(np.array([[0., 0, .01]]), body, w, bones, 1.)[0], "hand.R")

    def test_deviation_from_the_bone(self):
        m = np.eye(4); m[:3, 3] = 1, 2, 3
        self.assertAlmostEqual(parts.deviation(self.hat, self.hat + [1, 2, 3], m), 0)
        bent = self.hat + [1, 2, 3]; bent[4, 0] += .5
        self.assertAlmostEqual(parts.deviation(self.hat, bent, m), .5)

    def test_suggestions(self):
        self.assertEqual(parts.suggest("Knight", True, 0), "body")
        self.assertEqual(parts.suggest("IronHelmet.001", False, 0), '--rigid "IronHelmet.001"')
        self.assertEqual(parts.suggest("Ground", False, 0), '--ignore "Ground"')
        self.assertIn("smooth", parts.suggest("Chatter", False, 0))
        self.assertIn("far", parts.suggest("Thing", False, .5))


class Launcher(unittest.TestCase):
    def test_default_command_is_unchanged(self):
        cmd = autorig.command("b", "in", "out", ["glb"])
        self.assertFalse([a for a in cmd if a.startswith(("--rigid", "--ignore", "--list"))])

    def test_options_survive_the_crash_retry(self):
        cmds = []

        def popen(cmd, **_):
            cmds.append(cmd)
            p = MagicMock()
            p.stdout = io.StringIO("AUTORIG | Generating Blender heat weights\n")
            p.wait.return_value = -11 if len(cmds) == 1 else 1
            return p
        with tempfile.TemporaryDirectory() as d, patch.object(autorig.subprocess, "Popen", side_effect=popen):
            autorig.run_job("b", Path(d) / "m.glb", Path(d), ["glb"], emit=lambda x: None, rigid=["-Hat=head", "Sword"], ignore=["Floor"])
        self.assertEqual(len(cmds), 2)
        for cmd in cmds:
            self.assertEqual(cmd[-3:], ["--rigid=-Hat=head", "--rigid=Sword", "--ignore=Floor"])

    def test_list_parts_prints_objects_without_a_job(self):
        done = MagicMock(returncode=0, stdout='noise\nAUTORIG | PART "Hat" | 8 vertices | --rigid "Hat"\n')
        with tempfile.TemporaryDirectory() as d:
            model = Path(d) / "m.glb"
            model.touch()
            argv = ["autorig.py", str(model), "--blender", str(model), "--output", str(Path(d) / "out"), "--list-parts", "--ignore", "Floor"]
            out = io.StringIO()
            with patch.object(sys, "argv", argv), patch.object(sys, "stdout", out), \
                    patch.object(autorig.subprocess, "run", return_value=done) as ran:
                self.assertEqual(autorig.main(), 0)
            self.assertEqual(ran.call_args[0][0][-2:], ["--ignore=Floor", "--list-parts"])
            self.assertIn('"Hat" | 8 vertices', out.getvalue())
            self.assertNotIn("noise", out.getvalue())
            self.assertEqual([p.name for p in Path(d).iterdir()], ["m.glb"])


if __name__ == "__main__":
    unittest.main()
