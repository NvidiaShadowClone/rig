"""The exported GLB must still be the model that was imported. No Blender needed."""
import json, struct, tempfile, unittest
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
from mesh_tools import ROOT, load_glb
import fidelity

TYPES = {1: "SCALAR", 2: "VEC2", 3: "VEC3", 4: "VEC4", 16: "MAT4"}
CODES = {"f4": 5126, "u1": 5121, "u2": 5123, "u4": 5125}


class Glb:
    """A tiny skinned GLB writer; the mesh is given in Blender's Z-up axes."""
    def __init__(self):
        self.blob = b""
        self.doc = dict(asset={"version": "2.0"}, accessors=[], bufferViews=[], nodes=[], meshes=[], skins=[],
                        materials=[], textures=[], images=[], scene=0, scenes=[{"nodes": []}])

    def view(self, raw, **extra):
        self.blob += b"\0" * (-len(self.blob) % 4)
        self.doc["bufferViews"].append(dict(buffer=0, byteOffset=len(self.blob), byteLength=len(raw), **extra))
        self.blob += raw
        return len(self.doc["bufferViews"]) - 1

    def add(self, a, kind, padding=0, **extra):
        a = np.asarray(a, "<" + kind)
        a = a.reshape(len(a), -1)
        raw = a.tobytes()
        if padding:
            rows = a.view(np.uint8).reshape(len(a), -1)
            raw = np.pad(rows, ((0, 0), (0, padding)), constant_values=205).tobytes()
            extra_view = {"byteStride": rows.shape[1] + padding}
        else:
            extra_view = {}
        self.doc["accessors"].append(dict(bufferView=self.view(raw, **extra_view), componentType=CODES[kind],
                                          count=len(a), type=TYPES[a.shape[1]], **extra))
        return len(self.doc["accessors"]) - 1

    def material(self, name, image=None):
        entry = {"name": name}
        if image:
            self.doc["images"].append(dict(name=image, mimeType="image/png", bufferView=self.view(b"\x89PNG....")))
            self.doc["textures"].append({"source": len(self.doc["images"]) - 1})
            entry["pbrMetallicRoughness"] = {"baseColorTexture": {"index": len(self.doc["textures"]) - 1}}
        self.doc["materials"].append(entry)
        return len(self.doc["materials"]) - 1

    def skin(self):
        """Two joints below a turned and scaled armature node, with matching inverse binds."""
        s = np.sqrt(.5)
        base = len(self.doc["nodes"])
        self.doc["nodes"] += [dict(name="Rig", rotation=[s, 0, 0, s], scale=[2, 2, 2], children=[base + 1]),
                              dict(name="root", translation=[0, .4, 0], children=[base + 2]),
                              dict(name="tip", translation=[.1, .2, .3], rotation=[0, s, 0, s])]
        self.doc["scenes"][0]["nodes"].append(base)
        top = np.array([[2., 0, 0, 0], [0, 0, -2, 0], [0, 2, 0, 0], [0, 0, 0, 1]])
        root = np.eye(4); root[:3, 3] = 0, .4, 0
        tip = np.array([[0., 0, 1, .1], [0, 1, 0, .2], [-1, 0, 0, .3], [0, 0, 0, 1]])
        binds = np.linalg.inv(np.stack([top @ root, top @ root @ tip]))
        self.doc["skins"].append(dict(joints=[base + 1, base + 2],
                                      inverseBindMatrices=self.add(binds.transpose(0, 2, 1).reshape(2, 16), "f4")))
        return len(self.doc["skins"]) - 1

    def mesh(self, name, v, t, uvs=1, material=None, skin=None, padding=0, node=None):
        attributes = {"POSITION": self.add(np.stack([v[:, 0], v[:, 2], -v[:, 1]], 1), "f4", padding)}
        for i in range(uvs):
            attributes["TEXCOORD_%d" % i] = self.add(np.zeros((len(v), 2)), "u2", normalized=True)
        if skin is not None:
            tip = np.round(255 * (v[:, 2] - v[:, 2].min()) / np.ptp(v[:, 2]))
            joints = np.zeros((len(v), 4)); joints[:, 1] = 1
            attributes["JOINTS_0"] = self.add(joints, "u1", padding)
            attributes["WEIGHTS_0"] = self.add(np.stack([255 - tip, tip, 0 * tip, 0 * tip], 1), "u1", normalized=True)
        primitive = dict(attributes=attributes, indices=self.add(t.reshape(-1, 1), "u4"))
        if material is not None:
            primitive["material"] = material
        self.doc["meshes"].append(dict(name=name + "Data", primitives=[primitive]))
        entry = dict(name=name, mesh=len(self.doc["meshes"]) - 1, **(node or {}))
        if skin is not None:
            entry["skin"] = skin
        self.doc["nodes"].append(entry)
        self.doc["scenes"][0]["nodes"].append(len(self.doc["nodes"]) - 1)

    def save(self, path):
        doc = dict(self.doc, buffers=[{"byteLength": len(self.blob)}])
        text = json.dumps(doc).encode(); text += b" " * (-len(text) % 4)
        blob = self.blob + b"\0" * (-len(self.blob) % 4)
        path.write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(text) + len(blob)) + struct.pack("<I4s", len(text), b"JSON")
                         + text + struct.pack("<I4s", len(blob), b"BIN\0") + blob)


def blender_mesh(name, t, uvs, material, image=None, colours=0):
    """The few attributes fingerprint() reads from a Blender object."""
    class Polygons(list):
        def foreach_get(self, _, out):
            out[:] = 0
    nodes = [NS(type="TEX_IMAGE", image=NS(name=image, filepath="//textures\\skin.png", size=(4, 4)))] if image else []
    slots = [NS(name=material, node_tree=NS(nodes=nodes))] if material else []
    class Object(NS):
        __hash__ = object.__hash__
    return Object(name=name, data=NS(uv_layers=[NS(name="UV%d" % i) for i in range(uvs)], materials=slots,
                                 color_attributes=[NS(name="Col")] * colours, polygons=Polygons(t)))


V, T = load_glb(ROOT / "examples" / "mannequin_T.glb")
HEIGHT = float(np.ptp(V[:, 2]))


class SourceFidelityTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "character.glb"

    def source(self, uvs=1, material="Skin", image="Skin.png", colours=0, v=V):
        o = blender_mesh("Body", T, uvs, material, image, colours)
        return fidelity.fingerprint([o], {o: (v, None, T)})

    def export(self, v=V, t=T, uvs=1, material="Skin", image="skin", padding=0, skinned=True, node=None, name="Body"):
        glb = Glb()
        index = glb.material(material, image) if material else None
        glb.mesh(name, v, t, uvs, index, glb.skin() if skinned else None, padding, node)
        glb.save(self.path)

    def check(self, source=None, rotation=None):
        result = fidelity.check(self.path, source or self.source(), rotation, HEIGHT)
        json.dumps(result, allow_nan=False)
        return result

    def lost(self, result, check):
        self.assertEqual(result["status"], "WARNING")
        self.assertEqual({r["check"] for r in result["table"] if r["status"] != "PASS"}, {check}, result["warnings"])
        self.assertTrue(result["warnings"])

    def test_skinned_rest_pose_passes(self):
        self.export()
        result = self.check()
        self.assertEqual((result["status"], result["warnings"]), ("PASS", []))
        self.assertLess(result["max_rest_shift"], 1e-6)

    def test_stride_padding_is_skipped(self):
        self.export(padding=8)
        self.assertEqual(self.check()["status"], "PASS")

    def test_vertices_split_at_seams_pass(self):
        self.export(v=V[T.ravel()], t=np.arange(T.size).reshape(-1, 3))
        self.assertEqual(self.check()["status"], "PASS")

    def test_unskinned_mesh_uses_its_node_transform(self):
        self.export(v=(V - [1, 2, 3]) / 2, skinned=False, node=dict(translation=[1, 3, -2], scale=[2, 2, 2]))
        self.assertEqual(self.check()["status"], "PASS")

    def test_intended_reorientation_is_not_a_shift(self):
        turn = np.array([[0., -1, 0], [1, 0, 0], [0, 0, 1]])
        self.export(v=V @ turn.T)
        self.assertEqual(self.check(rotation=turn.tolist())["status"], "PASS")
        self.lost(self.check(), "rest position")

    def test_shift_is_reported_above_a_thousandth_of_height(self):
        self.export(v=V + [0, 0, .0008 * HEIGHT])
        self.assertEqual(self.check()["status"], "PASS")
        self.export(v=V + [.0012 * HEIGHT, 0, 0])
        result = self.check()
        self.lost(result, "rest position")
        self.assertAlmostEqual(result["max_rest_shift"], .0012, places=5)

    def test_scale_is_reported(self):
        for factor in (1.01, .01, 100):
            self.export(v=V * factor)
            self.lost(self.check(), "rest position")

    def test_one_displaced_vertex_inside_the_bounds_is_reported(self):
        inside = int(np.argmin(np.abs(V - V.mean(0)).sum(1)))
        moved = V.copy(); moved[inside] = V.mean(0) + .01 * HEIGHT
        self.export(v=moved)
        self.lost(self.check(), "rest position")

    def test_missing_uv_set_is_reported(self):
        self.export(uvs=0)
        self.lost(self.check(), "UV sets")
        self.export(uvs=1)
        self.lost(self.check(self.source(uvs=2)), "UV sets")

    def test_missing_material_is_reported(self):
        self.export(material=None)
        result = self.check(self.source(image=None))
        self.lost(result, "materials")
        self.assertIn("Skin", result["warnings"][0])

    def test_missing_image_is_reported(self):
        self.export(image=None)
        self.lost(self.check(), "images")

    def test_image_left_out_of_its_material_is_reported(self):
        self.export()
        data = self.path.read_bytes()
        self.path.write_bytes(data.replace(b'"baseColorTexture"', b'"unusedColorValue"'))
        self.lost(self.check(), "images")

    def test_combined_image_names_are_recognised(self):
        self.export(image="Metal-Skin-Rough")
        self.assertEqual(self.check()["status"], "PASS")

    def test_missing_colours_are_reported(self):
        self.export()
        self.lost(self.check(self.source(colours=1)), "colour attributes")

    def test_missing_triangles_are_reported(self):
        # Every vertex is still used, so only the triangle count can show it.
        counts = np.bincount(T.ravel())
        spare = next(i for i, tri in enumerate(T) if counts[tri].min() > 1)
        self.export(t=np.delete(T, spare, 0))
        self.lost(self.check(), "triangles")

    def test_missing_mesh_is_reported(self):
        self.export(name="Other")
        result = self.check()
        self.assertEqual(result["status"], "WARNING")
        self.assertIn("Body", " ".join(result["warnings"]))

    def test_image_that_was_never_loaded_is_named_but_not_called_lost(self):
        self.export(image=None)
        source = self.source(); source[0]["images"][0]["readable"] = False
        result = self.check(source)
        self.assertIn("could not be read", result["warnings"][0])

    def test_unreadable_glb_is_a_warning_not_a_crash(self):
        for raw in (b"", b"not a glb at all, just text", b"glTF" + b"\0" * 40):
            self.path.write_bytes(raw)
            result = self.check()
            self.assertEqual(result["status"], "NOT_CHECKED")
            self.assertTrue(result["warnings"])

    def test_failed_fingerprint_is_a_warning_not_a_crash(self):
        self.export()
        result = self.check(fidelity.take([None], {}))
        self.assertEqual(result["status"], "NOT_CHECKED")
        self.assertEqual(fidelity.summary(fidelity.take([None], {})), [])

    def test_missing_optional_parts(self):
        """No indices, no names, no scene list and an accessor without a buffer view."""
        glb = Glb()
        glb.mesh("Body", V[T.ravel()], T, 1)
        primitive = glb.doc["meshes"][0]["primitives"][0]
        del primitive["indices"], glb.doc["scenes"], glb.doc["scene"]
        glb.doc["accessors"][primitive["attributes"]["TEXCOORD_0"]].pop("bufferView")
        glb.save(self.path)
        self.assertEqual(self.check(self.source(material=None, image=None))["status"], "PASS")

    def test_real_example_with_two_meshes(self):
        path = ROOT / "examples" / "mannequin_layer.glb"
        parts = fidelity.read_glb(path)
        self.assertEqual([p["name"] for p in parts], ["FixtureBody", "TorsoLayer"])
        self.assertEqual([p["uv"] for p in parts], [1, 0])
        v, t = load_glb(path)
        np.testing.assert_allclose(parts[0]["points"], v[np.unique(t)], atol=1e-7)
        self.assertEqual(parts[0]["triangles"], len(t))


class NearestTests(unittest.TestCase):
    def test_matches_brute_force(self):
        rng = np.random.default_rng(4)
        a, b = rng.normal(size=(60, 3)), rng.normal(size=(500, 3)) * [1, .2, 3]
        expected = np.linalg.norm(a[:, None] - b[None], axis=2).min(1)
        np.testing.assert_allclose(fidelity.nearest(a, b, 1e-3), expected)


if __name__ == "__main__":
    unittest.main()
