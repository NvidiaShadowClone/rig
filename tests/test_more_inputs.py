"""Shared input list, file collection and plain error text. No Blender needed."""
import contextlib, io, json, struct, sys, tempfile, unittest
from types import SimpleNamespace
from unittest import mock
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import autorig
from engine import formats

NEW = {".ply", ".usd", ".usda", ".usdc", ".usdz", ".vrm", ".blend"}
OLD = {".glb", ".gltf", ".fbx", ".obj", ".stl"}


def glb(document):
    body = json.dumps(document).encode()
    body += b" " * (-len(body) % 4)
    return struct.pack("<4sII", b"glTF", 2, 20 + len(body)) + struct.pack("<I4s", len(body), b"JSON") + body


class SharedListTests(unittest.TestCase):
    def test_old_and_new_types_are_listed_once(self):
        self.assertEqual(set(formats.EXTS), OLD | NEW)
        self.assertEqual(len(formats.EXTS), len(set(formats.EXTS)))
        self.assertIs(autorig.EXTS, formats.EXTS)

    def test_picker_pattern_covers_every_type(self):
        self.assertEqual(formats.PATTERN.split(), ["*" + e for e in formats.EXTS])

    def test_windows_use_the_shared_list(self):
        for name in ("quick.py", "desktop.py"):
            text = (ROOT / name).read_text(encoding="utf-8")
            self.assertIn("PATTERN", text, name)
            self.assertNotIn("*.obj", text, name)
        self.assertNotIn("Supported inputs: OBJ", (ROOT / "engine" / "worker.py").read_text(encoding="utf-8"))


class CollectionTests(unittest.TestCase):
    def test_files_and_folders(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d).resolve()
            for e in formats.EXTS: (d / ("a" + e)).touch()
            (d / "UPPER.BLEND").touch()
            for skip in ("a.blend1", "a.dae", "a.txt"): (d / skip).touch()
            found = {p.name for p in autorig.model_files([d])}
            self.assertEqual(found, {"a" + e for e in formats.EXTS if e != ".blend"} | {"UPPER.BLEND"})
            self.assertEqual(list(autorig.model_files([d / "a.vrm", d, d / "a.vrm"])).count(d / "a.vrm"), 1)
            self.assertEqual(list(autorig.model_files([d / "a.dae"])), [])

    def test_folder_skips_a_blend_beside_its_export(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d).resolve()
            for n in ("character.blend", "character.fbx", "character.glb", "alone.blend"): (d / n).touch()
            self.assertEqual([p.name for p in autorig.model_files([d])], ["alone.blend", "character.fbx", "character.glb"])
            named = d / "character.blend"
            self.assertEqual(list(autorig.model_files([named])), [named])
            self.assertIn(named, list(autorig.model_files([d, named])))

    def test_only_files_named_directly_are_refused(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            for n in ("a.dae", "b.dae", "a.glb"): (d / n).touch()
            self.assertEqual(autorig.refused([d]), [])
            self.assertEqual(autorig.refused([d / "a.dae", d / "b.dae", d / "a.glb"]), [formats.unsupported(d / "a.dae")])

    def test_command_line_names_the_type(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "a.dae").touch(); (d / "empty").mkdir()
            for path, start in ((d / "a.dae", "Cannot open .dae files"), (d / "empty", "No supported input files")):
                err = io.StringIO()
                with mock.patch.object(sys, "argv", ["autorig.py", str(path), "--blender", sys.executable]), \
                        contextlib.redirect_stderr(err), self.assertRaises(SystemExit):
                    autorig.main()
                self.assertIn(start, err.getvalue())
                self.assertIn("Supported inputs: FBX", err.getvalue())


class ErrorTextTests(unittest.TestCase):
    def problem(self, name, data):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / name
            p.write_bytes(data)
            result = formats.problem(p)
            self.assertEqual(p.read_bytes(), data)
            return result

    def test_unsupported_names_every_type(self):
        text = formats.unsupported(Path("a.dae"))
        self.assertIn(".dae", text)
        for label in formats.LABELS: self.assertIn(label, text)

    def test_unsupported_without_extension(self):
        self.assertIn("no file extension", formats.unsupported(Path("model")))

    def test_ply(self):
        head = b"ply\nformat ascii 1.0\nelement vertex 3\n"
        self.assertIsNone(self.problem("a.ply", head + b"element face 1\nend_header\n"))
        self.assertIsNone(self.problem("a.ply", (head + b"element face 1\nend_header\n").replace(b"\n", b"\r\n")))
        self.assertIn("points only", self.problem("a.ply", head + b"end_header\nelement face 9\n"))
        self.assertIn("points only", self.problem("a.ply", head + b"element face 0\nend_header\n"))
        self.assertIn("not a valid PLY", self.problem("a.ply", b"solid"))

    def test_ply_header_that_does_not_end(self):
        head = b"ply\nformat ascii 1.0\nelement vertex 3\n"
        self.assertIn("not a valid PLY", self.problem("a.ply", head))
        long = head + b"comment x\n" * 1200
        self.assertIsNone(self.problem("a.ply", long + b"element face 1\nend_header\n"))

    def test_main_window_shows_new_messages_whole(self):
        import quick
        texts = [v for k, v in vars(formats).items() if k.startswith(("BLEND_", "USD_"))]
        self.assertEqual(len(texts), 6)
        for text in texts + [formats.unsupported(Path("a.dae"))]:
            self.assertEqual(quick.guidance(text), text)

    def test_ignored_blend_objects_are_named(self):
        def thing(name, kind, instance="NONE"):
            return SimpleNamespace(name=name, type=kind, instance_type=instance)
        plain = [thing("body", "MESH"), thing("root", "EMPTY"), thing("lamp", "LIGHT")]
        self.assertEqual(formats.ignored(plain), [])
        text, = formats.ignored(plain + [thing("hair", "CURVE"), thing("boots", "EMPTY", "COLLECTION")])
        self.assertIn("hair, boots.", text)
        self.assertIn("and 2 more", formats.ignored([thing(str(i), "META") for i in range(7)])[0])

    def test_frame_rate(self):
        for rate in (24, 30, 60, 23.976, 29.97, .5, 48000):
            fps, base = formats.frame_rate(rate)
            self.assertIsInstance(fps, int)
            self.assertTrue(1 <= fps <= 32767)
            self.assertAlmostEqual(fps / base, rate)

    def test_vrm(self):
        self.assertIsNone(self.problem("a.vrm", glb({"asset": {"version": "2.0"}})))
        for bad in (b"", b"glTF", b"PK\x03\x04" + b"0" * 40, glb({})[:21], glb([])):
            self.assertIn("not a valid VRM", self.problem("a.vrm", bad))

    def test_other_types_are_left_to_blender(self):
        self.assertIsNone(self.problem("a.blend", b"junk"))

    def test_reader_error_is_one_plain_line(self):
        text = formats.unreadable(Path("a.usdz"), RuntimeError("Error: cannot open\nmore\n"))
        self.assertEqual(text, "Blender could not read this USDZ file: cannot open")
        self.assertEqual(formats.unreadable(Path("a.blend"), RuntimeError("")), "Blender could not read this BLEND file")

    def test_vrm_note(self):
        self.assertIn("licence", formats.notes(Path("A.VRM"))[0])
        self.assertEqual(formats.notes(Path("a.glb")), [])


if __name__ == "__main__": unittest.main()
