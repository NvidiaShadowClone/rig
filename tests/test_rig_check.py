"""Tests for rig_check.py. Every file is built in memory; no Blender, no NumPy."""
import base64, contextlib, io, json, random, struct, sys, tempfile, unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import rig_check

EYE = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
DOWN = EYE[:13] + [-1] + EYE[14:]
JOINTS = [(0, 0, 0, 0), (0, 1, 0, 0), (1, 0, 0, 0), (0, 1, 0, 0)]
WEIGHTS = [(1, 0, 0, 0), (.5, .5, 0, 0), (1, 0, 0, 0), (.5, .5, 0, 0)]


class Rig:
    """Two bones and four vertices; vertices 1 and 3 are copies of one point on a seam."""
    def __init__(self, joints=JOINTS, weights=WEIGHTS, joint_format="H", weight_format="f", ibm=(EYE, DOWN)):
        self.blob = bytearray()
        self.doc = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0, 3]}],
                    "nodes": [{"name": "Armature", "children": [1]}, {"name": "hips", "children": [2]},
                              {"name": "spine", "translation": [0, 1, 0]}, {"name": "body", "mesh": 0, "skin": 0}],
                    "bufferViews": [], "accessors": []}
        at = {"POSITION": self.add([(0, 0, 0), (1, 1, 0), (0, 2, 0), (1, 1, 0)], "f"),
              "JOINTS_0": self.add(joints, joint_format), "WEIGHTS_0": self.add(weights, weight_format)}
        self.at = at
        self.doc["meshes"] = [{"primitives": [{"attributes": at}]}]
        self.doc["skins"] = [{"joints": [1, 2], "inverseBindMatrices": self.add(ibm, "f")}]

    def view(self, data, **more):
        self.blob += bytes(-len(self.blob) % 4)
        self.doc["bufferViews"].append({"buffer": 0, "byteOffset": len(self.blob), "byteLength": len(data), **more})
        self.blob += data
        return len(self.doc["bufferViews"]) - 1

    def add(self, rows, form, pad=0):
        data = b"".join(struct.pack(f"<{len(r)}{form}", *r) + bytes(pad) for r in rows)
        size = struct.calcsize(f"<{len(rows[0])}{form}")
        view = self.view(data[:len(data) - pad], **({"byteStride": size + pad} if pad else {}))
        kind = {1: "SCALAR", 3: "VEC3", 4: "VEC4", 16: "MAT4"}[len(rows[0])]
        self.doc["accessors"].append({"bufferView": view, "count": len(rows), "type": kind,
                                      "componentType": {"f": 5126, "H": 5123, "B": 5121}[form]})
        if form in "BH" and rows and max(map(max, rows)) > 50:
            self.doc["accessors"][-1]["normalized"] = True
        return len(self.doc["accessors"]) - 1

    def glb(self):
        self.doc["buffers"] = [{"byteLength": len(self.blob)}]
        text = json.dumps(self.doc).encode()
        text += b" " * (-len(text) % 4)
        blob = bytes(self.blob) + bytes(-len(self.blob) % 4)
        return (struct.pack("<III", 0x46546C67, 2, 28 + len(text) + len(blob)) + struct.pack("<II", len(text), 0x4E4F534A)
                + text + struct.pack("<II", len(blob), 0x4E4942) + blob)


class RigCheck(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)

    def check(self, rig, name="model.glb"):
        path = self.dir / name
        path.write_bytes(rig if isinstance(rig, bytes) else rig.glb())
        return rig_check.check_file(path)

    def found(self, rig, code, level, exit_code=None):
        report = self.check(rig)
        hits = [f for f in report["findings"] if f["code"] == code]
        self.assertTrue(hits, f"{code} not in {report['findings']}")
        self.assertEqual(hits[0]["level"], level)
        self.assertEqual(report["exit_code"], {"unreadable": 2, "problem": 1}.get(level, 0) if exit_code is None else exit_code)
        return hits[0]

    def clean(self, rig, name="model.glb"):
        report = self.check(rig, name)
        self.assertEqual((report["findings"], report["exit_code"], report["result"]), ([], 0, "clean"))
        return report

    def test_clean(self):
        report = self.clean(Rig())
        self.assertEqual((report["skins"], report["joints"], report["skinned_vertices"]), (1, 2, 4))

    # accessors
    def test_integer_weights_and_stride(self):
        self.clean(Rig(weights=[(255, 0, 0, 0), (128, 127, 0, 0), (255, 0, 0, 0), (128, 127, 0, 0)],
                       joint_format="B", weight_format="B"))
        self.clean(Rig(weights=[(65535, 0, 0, 0), (32768, 32767, 0, 0), (65535, 0, 0, 0), (32768, 32767, 0, 0)], weight_format="H"))
        rig = Rig()
        rig.at["WEIGHTS_0"] = rig.add(WEIGHTS, "f", pad=8)
        self.clean(rig)

    def test_sparse(self):
        rig = Rig(weights=[(1, 0, 0, 0)] * 4)
        acc = rig.doc["accessors"][rig.at["WEIGHTS_0"]]
        acc["sparse"] = {"count": 2, "indices": {"bufferView": rig.view(bytes([1, 3])), "componentType": 5121},
                         "values": {"bufferView": rig.view(struct.pack("<8f", .5, .5, 0, 0, .5, .5, 0, 0))}}
        self.clean(rig)
        del acc["bufferView"]  # zeros underneath, so vertices 0 and 2 lose their weights
        self.assertEqual(self.found(rig, "unweighted-vertices", "problem")["count"], 2)
        acc["sparse"]["indices"]["bufferView"] = rig.view(bytes([3, 1]))
        self.found(rig, "bad-accessor", "problem")

    def test_external_and_data_uri(self):
        rig = Rig(); rig.glb()
        rig.doc["buffers"][0]["uri"] = "my%20rig.bin"
        text = lambda: json.dumps(rig.doc).encode()
        report = self.check(text(), "model.gltf")
        self.assertEqual(report["exit_code"], 2)
        self.assertIn("my rig.bin", report["findings"][0]["message"])
        (self.dir / "my rig.bin").write_bytes(rig.blob)
        self.clean(text(), "model.gltf")
        rig.doc["buffers"][0]["uri"] = "data:application/octet-stream;base64," + base64.b64encode(rig.blob).decode()
        self.clean(text(), "model.gltf")
        for uri in ("https://example.com/a.bin", "//host/share/a.bin", "C:/a.bin", "data:;base64,@@@", 5):
            rig.doc["buffers"][0]["uri"] = uri
            self.assertEqual(self.check(text(), "model.gltf")["exit_code"], 2, uri)

    def test_accessor_past_buffer(self):
        rig = Rig()
        rig.doc["accessors"][rig.at["WEIGHTS_0"]]["count"] = 400
        self.found(rig, "bad-accessor", "problem")

    def test_not_finite(self):
        self.found(Rig(weights=[(float("nan"), 0, 0, 0)] + WEIGHTS[1:]), "bad-accessor", "problem")

    def test_compressed_is_not_called_clean(self):
        rig = Rig()
        rig.doc["meshes"][0]["primitives"][0]["extensions"] = {"KHR_draco_mesh_compression": {}}
        self.found(rig, "compressed", "unreadable")

    # weights
    def test_joint_out_of_range(self):
        self.found(Rig(joints=[(2, 0, 0, 0)] + JOINTS[1:]), "joint-out-of-range", "problem")
        self.found(Rig(joints=[(0, 9, 0, 0)] + JOINTS[1:]), "joint-out-of-range", "problem")

    def test_weight_sums(self):
        self.assertEqual(self.found(Rig(weights=[(.8, 0, 0, 0)] + WEIGHTS[1:]), "weight-sum", "problem")["count"], 1)
        self.found(Rig(weights=[(.9999, 0, 0, 0)] + WEIGHTS[1:]), "weight-sum-rounding", "warning")
        self.found(Rig(weights=[(254, 0, 0, 0), (128, 127, 0, 0), (255, 0, 0, 0), (128, 127, 0, 0)], weight_format="B"),
                   "weight-sum", "problem")
        self.found(Rig(weights=[(1.5, -.5, 0, 0)] + WEIGHTS[1:]), "negative-weight", "problem")
        self.found(Rig(joints=[(0, 0, 0, 0)] + JOINTS[1:], weights=[(.5, .5, 0, 0)] + WEIGHTS[1:]), "repeated-joint", "problem")

    def test_unweighted(self):
        self.assertEqual(self.found(Rig(weights=[(0, 0, 0, 0)] + WEIGHTS[1:]), "unweighted-vertices", "problem")["count"], 1)

    def test_second_set(self):
        rig = Rig(weights=[(.25, .25, .25, .125)] * 4, joints=[(0, 1, 2, 3)] * 4, ibm=(EYE, DOWN) + (EYE,) * 3)
        rig.doc["nodes"][1]["children"] += [4, 5, 6]
        rig.doc["nodes"] += [{"name": n} for n in "abc"]
        rig.doc["skins"][0]["joints"] += [4, 5, 6]
        rig.at["JOINTS_1"] = rig.add([(4, 0, 0, 0)] * 4, "B")
        self.found(rig, "weight-sets", "problem")
        rig.at["WEIGHTS_1"] = rig.add([(.125, 0, 0, 0)] * 4, "f")
        hit = self.found(rig, "over-4-influences", "warning")
        self.assertEqual(hit["count"], 4)
        self.assertFalse([f for f in self.check(rig)["findings"] if f["level"] == "problem"])

    def test_missing_weights(self):
        rig = Rig()
        del rig.at["JOINTS_0"], rig.at["WEIGHTS_0"]
        self.found(rig, "no-weights", "problem")

    def test_seam(self):
        hit = self.found(Rig(weights=WEIGHTS[:3] + [(.8, .2, 0, 0)]), "seam-weights", "problem")
        self.assertEqual(hit["count"], 1)
        # the same influences listed in another order are the same weights
        self.clean(Rig(joints=JOINTS[:3] + [(1, 0, 0, 0)]))

    # skeleton
    def test_unused_joint(self):
        rig = Rig(joints=[(0, 0, 0, 0)] * 4, weights=[(1, 0, 0, 0)] * 4)
        self.assertIn("spine", self.found(rig, "unused-joints", "note")["message"])

    def test_duplicate_names(self):
        rig = Rig(); rig.doc["nodes"][2]["name"] = "hips"
        self.found(rig, "duplicate-joint-names", "warning")

    def test_bind_matrices(self):
        self.assertIn("spine", self.found(Rig(ibm=(EYE, EYE)), "bind-pose", "warning")["message"])
        self.found(Rig(ibm=(EYE,)), "bind-matrices", "problem")
        self.found(Rig(ibm=(EYE, [0] * 16)), "bind-matrices", "problem")
        self.found(Rig(ibm=(EYE, [1, 0, 0, 0, 1, 0, 0, 0] + EYE[8:])), "bind-matrices", "problem")
        moved = Rig(); moved.doc["nodes"][0].update(translation=[5, 0, 0], rotation=[0, 0, 1, 0], scale=[.01] * 3)
        self.clean(moved)  # a moved armature moves every joint alike

    def test_scale(self):
        for scale, code in (([1, 2, 1], "non-uniform-scale"), ([-1, 1, 1], "negative-scale"), ([0, 0, 0], "zero-scale")):
            rig = Rig(); rig.doc["nodes"][2]["scale"] = scale
            self.found(rig, code, "warning")
        rig = Rig(); rig.doc["nodes"][2] = {"name": "spine", "matrix": [-1] + EYE[1:13] + [1] + EYE[14:]}
        self.found(rig, "negative-scale", "warning")

    def test_skins(self):
        rig = Rig()
        rig.doc["skins"].append(dict(rig.doc["skins"][0], joints=[2, 1]))
        self.found(rig, "several-skins", "note")
        rig.doc["skins"][1]["joints"] = [2]
        self.found(rig, "several-skins", "warning")
        rig = Rig(); del rig.doc["skins"], rig.doc["nodes"][3]["skin"]
        self.found(rig, "no-skin", "problem")

    def test_hierarchy(self):
        rig = Rig(); rig.doc["nodes"][2]["children"] = [1]
        self.found(rig, "node-tree", "problem")
        rig = Rig(); rig.doc["nodes"][1]["children"] = []
        self.found(rig, "no-common-root", "problem")
        rig = Rig(); rig.doc["skins"][0]["joints"] = [1, 77]
        self.found(rig, "bad-joint", "problem")
        rig = Rig(); rig.doc["nodes"][3]["skin"] = 4
        self.found(rig, "bad-skin", "problem")

    def test_animation(self):
        rig = Rig()
        times, turns = rig.add([(0,), (1,)], "f"), rig.add([(0, 0, 0, 1)] * 2, "f")
        channel = {"sampler": 0, "target": {"node": 2, "path": "rotation"}}
        rig.doc["animations"] = [{"name": "wave", "channels": [channel], "samplers": [{"input": times, "output": turns}]}]
        self.clean(rig)
        channel["target"]["node"] = 99
        self.assertIn("wave", self.found(rig, "animation-target", "problem")["message"])
        del channel["target"]["node"]
        self.found(rig, "animation-target", "warning")
        channel.update(sampler=3, target={"node": 2, "path": "rotation"})
        self.found(rig, "animation-sampler", "problem")

    # damaged files
    def test_unreadable(self):
        good = Rig().glb()
        old = Rig(); old.doc["asset"]["version"] = "1.0"
        odd = Rig(); odd.doc["nodes"] = 7
        for data in (b"", b"glTF", good[:40], good[:-8], b"\x89PNG\r\n\x1a\n" + bytes(50), b"{", b"[]", b"[" * 100000,
                     good[:4] + b"\1" + good[5:], good[:20] + b"\xff" + good[21:], old, odd):
            report = self.check(data)
            self.assertEqual((report["exit_code"], report["result"]), (2, "unreadable"))
            self.assertTrue(report["findings"][0]["message"])
        self.assertEqual(rig_check.check_file(self.dir / "absent.glb")["exit_code"], 2)
        self.assertEqual(rig_check.check_file(self.dir)["exit_code"], 2)

    def test_random_damage_never_raises(self):
        rng = random.Random(4)
        junk = (None, -1, 0, 3, 10 ** 400, 1e999, float("nan"), "x", [], {}, [None], [[]], True, 2 ** 40)

        def slots(value):
            pairs = value.items() if isinstance(value, dict) else enumerate(value) if isinstance(value, list) else ()
            for key, child in pairs:
                yield value, key
                yield from slots(child)
        for turn in range(500):
            rig = Rig()
            rig.doc["animations"] = [{"channels": [{"sampler": 0, "target": {"node": 2}}], "samplers": [{"input": 0, "output": 0}]}]
            rig.doc["accessors"][2]["sparse"] = {"count": 1, "indices": {"bufferView": rig.view(b"\1"), "componentType": 5121},
                                                 "values": {"bufferView": rig.view(struct.pack("<4f", .5, .5, 0, 0))}}
            owner, key = rng.choice(list(slots(rig.doc)))
            owner[key] = rng.choice(junk)
            data = bytearray(rig.glb())
            if turn % 3 == 0:
                data[rng.randrange(len(data))] = rng.randrange(256)
            report = self.check(bytes(data))
            self.assertIn(report["exit_code"], (0, 1, 2))
            self.assertNotIn("internal", [f["code"] for f in report["findings"]], (key, report))
            json.dumps(report, allow_nan=False)

    # command line
    def run_main(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = rig_check.main([str(a) for a in args])
        return code, out.getvalue() + err.getvalue()

    def test_command(self):
        model, saved = self.dir / "a.glb", self.dir / "out.json"
        model.write_bytes(Rig().glb())
        code, text = self.run_main(model, "--json", saved)
        self.assertEqual(code, 0); self.assertIn("CLEAN", text)
        self.assertEqual(json.loads(saved.read_text(encoding="utf-8"))["result"], "clean")
        self.assertEqual(self.run_main(model, "--json", model)[0], 2)
        self.assertEqual(self.run_main(model, "--json", self.dir / "no" / "out.json")[0], 2)
        rig = Rig(); rig.doc["nodes"][2]["name"] = "hips"
        model.write_bytes(rig.glb())
        self.assertEqual(self.run_main(model)[0], 0)
        code, text = self.run_main(model, "--strict", "--json", saved)
        self.assertEqual(code, 1); self.assertIn("PROBLEMS", text)
        self.assertEqual(json.loads(saved.read_text(encoding="utf-8"))["exit_code"], 1)
        model.write_bytes(b"nope")
        self.assertEqual(self.run_main(model)[0], 2)

    def test_names_cannot_control_the_terminal(self):
        rig = Rig(); rig.doc["nodes"][1]["name"] = rig.doc["nodes"][2]["name"] = "\x1b[2Jhips\n"
        model = self.dir / "a.glb"; model.write_bytes(rig.glb())
        self.assertNotIn("\x1b", self.run_main(model)[1])


if __name__ == "__main__":
    unittest.main()
