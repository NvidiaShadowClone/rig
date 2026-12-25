"""Skinned character view in report.html. No Blender needed."""
import json, re, shutil, struct, subprocess, sys, tempfile, unittest
from html.parser import HTMLParser
from pathlib import Path
import numpy as np
from mesh_tools import ROOT, load_glb, edges_of, pose
sys.path.insert(0, str(ROOT))
import report_mesh
from report_view import write_report
from fit import Bone, fit, sampled_surface
from weights import geometry_weights

HOSTILE = "a</script><script>alert(1)</script>\"'&<!--"


def to_gltf(v):
    return np.stack([v[:, 0], v[:, 2], -v[:, 1]], axis=1)


def save_glb(path, v, t, w, bones, mesh_name="Body", ibm=None, kind="f4"):
    """Write a skinned GLB the way Blender lays it out: joints as nodes, four weights."""
    blob, views, accs = bytearray(), [], []

    def add(data, ctype, shape):
        blob.extend(b"\0" * (-len(blob) % 4))
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": data.nbytes})
        accs.append({"bufferView": len(views) - 1, "componentType": ctype, "count": len(data), "type": shape})
        blob.extend(data.tobytes())
        return len(accs) - 1

    top = np.argsort(-w, axis=1, kind="stable")[:, :4]
    ww = np.take_along_axis(w, top, axis=1)
    if top.shape[1] < 4:
        pad = 4 - top.shape[1]
        top, ww = np.pad(top, ((0, 0), (0, pad))), np.pad(ww, ((0, 0), (0, pad)))
    ww = ww / np.maximum(ww.sum(1, keepdims=True), 1e-12)
    at = {b.name: i for i, b in enumerate(bones)}
    heads = to_gltf(np.array([b.head for b in bones], float))
    nodes = [{"name": b.name, "translation": (heads[i] - (heads[at[b.parent]] if b.parent else 0)).tolist(),
              "children": [at[c.name] for c in bones if c.parent == b.name]} for i, b in enumerate(bones)]
    if ibm is None:
        ibm = np.tile(np.eye(4), (len(bones), 1, 1))
        ibm[:, 3, :3] = -heads
    attrs = {"POSITION": add(to_gltf(v).astype("<f4"), 5126, "VEC3"), "JOINTS_0": add(top.astype("u1"), 5121, "VEC4")}
    if kind == "f4":
        attrs["WEIGHTS_0"] = add(ww.astype("<f4"), 5126, "VEC4")
    else:
        attrs["WEIGHTS_0"] = add(np.round(ww * 65535).astype("<u2"), 5123, "VEC4")
        accs[-1]["normalized"] = True
    prim = {"attributes": attrs, "indices": add(t.ravel().astype("<u4"), 5125, "SCALAR")}
    skin = {"joints": list(range(len(bones))), "inverseBindMatrices": add(ibm.astype("<f4"), 5126, "MAT4")}
    n = len(nodes)
    nodes += [{"name": mesh_name, "mesh": 0, "skin": 0},
              {"name": "Rig", "children": [i for i, b in enumerate(bones) if not b.parent] + [n]}]
    doc = {"asset": {"version": "2.0"}, "scenes": [{"nodes": [n + 1]}], "nodes": nodes, "skins": [skin],
           "meshes": [{"name": mesh_name, "primitives": [prim]}], "accessors": accs, "bufferViews": views,
           "buffers": [{"byteLength": len(blob)}]}
    text = json.dumps(doc).encode()
    text += b" " * (-len(text) % 4)
    blob.extend(b"\0" * (-len(blob) % 4))
    Path(path).write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(text) + len(blob)) +
                           struct.pack("<I4s", len(text), b"JSON") + text +
                           struct.pack("<I4s", len(blob), b"BIN\0") + bytes(blob))


def tiny(names=("root", "tip")):
    bones = [Bone(names[0], np.array([0., 0, 0]), np.array([0., 0, 1]), None, "trunk"),
             Bone(names[1], np.array([0., 0, 1]), np.array([0., 0, 2]), names[0], "trunk")]
    v = np.array([[0., 0, 0], [1, 0, 0], [0, .5, 1], [1, .5, 1.], [0, 0, 2], [1, 0, 2]])
    t = np.array([[0, 1, 2], [1, 3, 2], [2, 3, 4], [3, 5, 4]])
    return v, t, np.array([[1, 0], [1, 0], [.5, .5], [.4, .6], [0, 1], [0, 1.]]), bones


def body():
    v, t = load_glb(ROOT / "examples" / "mannequin_A.glb")
    bones = fit(v, sampled_surface(v, t))[0]
    return v, t, geometry_weights(v, bones, edges_of(t))[0], bones


def decode(data):
    return report_mesh.decode(data["positions"], "f"), report_mesh.decode(data["joints"], "B"), \
        report_mesh.decode(data["weights"], "B"), report_mesh.decode(data["triangles"], "H")


def dense(data):
    p, j, w, t = (np.array(x) for x in decode(data))
    full = np.zeros((len(p) // 3, len(data["bones"])))
    for k in range(4):
        np.add.at(full, (np.arange(len(full)), j[k::4]), w[k::4] / 255)
    return p.reshape(-1, 3).astype(float), t.reshape(-1, 3), full


def as_bones(data):
    names = [b["name"] for b in data["bones"]]
    return [Bone(b["name"], np.array(b["head"]), np.array(b["head"]), names[b["parent"]] if b["parent"] >= 0 else None, "")
            for b in data["bones"]]


class Page(HTMLParser):
    VOID = {"meta", "input", "br", "link", "img"}

    def __init__(self, text):
        super().__init__()
        self.open, self.scripts, self.ids, self.labels, self.bad = [], [], [], [], []
        self.feed(text)
        self.close()

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs: self.ids.append(attrs["id"])
        if "for" in attrs: self.labels.append(attrs["for"])
        if attrs.get("src") or tag == "link": self.bad.append(tag)
        if tag == "script": self.scripts.append("")
        if tag not in self.VOID: self.open.append(tag)

    def handle_data(self, data):
        if self.open and self.open[-1] == "script": self.scripts[-1] += data

    def handle_endtag(self, tag):
        if tag not in self.open: self.bad.append("/" + tag); return
        while self.open.pop() != tag: self.bad.append("unclosed in " + tag)


class ViewerTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)
        self.glb = self.dir / "character.glb"

    def report(self, **data):
        text = write_report(self.dir, {"status": "PASS", **data}).read_text(encoding="utf-8")
        page = Page(text)
        self.assertEqual(page.bad, [])
        self.assertEqual(page.open, [])
        self.assertEqual(len(page.ids), len(set(page.ids)))
        self.assertLessEqual(set(page.labels), set(page.ids))
        return text, page

    def test_extracts_mesh_bones_and_weights(self):
        v, t, w, bones = tiny()
        for kind in ("f4", "u2"):
            save_glb(self.glb, v, t, w, bones, kind=kind)
            data = report_mesh.extract(self.glb)
            p, tri, full = dense(data)
            np.testing.assert_allclose(p, v, atol=1e-6)
            np.testing.assert_array_equal(tri, t)
            np.testing.assert_allclose(full, w, atol=1 / 255)
            np.testing.assert_allclose(full.sum(1), 1, atol=1e-12)
            self.assertEqual([(b["name"], b["parent"]) for b in data["bones"]], [("root", -1), ("tip", 0)])
            np.testing.assert_allclose(data["bones"][1]["head"], [0, 0, 1], atol=1e-6)
            self.assertFalse(data["reduced"])

    def test_bind_matrices_place_the_rest_mesh(self):
        v, t, w, bones = tiny()
        ibm = np.tile(np.eye(4), (2, 1, 1))
        ibm[:, 3, :3] = -to_gltf(np.array([b.head for b in bones])) + [3, 0, 0]
        save_glb(self.glb, v, t, w, bones, ibm=ibm)
        np.testing.assert_allclose(dense(report_mesh.extract(self.glb))[0], v + [3, 0, 0], atol=1e-5)

    def test_unweighted_vertices_are_counted_and_stay_put(self):
        v, t, w, bones = tiny()
        w[5] = 0
        save_glb(self.glb, v, t, w, bones)
        data = report_mesh.extract(self.glb)
        self.assertEqual(data["unweighted"], 1)
        np.testing.assert_allclose(dense(data)[0], v, atol=1e-6)

    def test_large_mesh_is_thinned_below_the_limit(self):
        n = 260
        x, z = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 2, n))
        v = np.stack([x.ravel(), np.zeros(n * n), z.ravel()], axis=1)
        q = (np.arange(n - 1)[:, None] * n + np.arange(n - 1)).ravel()
        t = np.concatenate([np.stack([q, q + 1, q + n], 1), np.stack([q + 1, q + n + 1, q + n], 1)])
        w = np.stack([v[:, 2] < 1, v[:, 2] >= 1], axis=1).astype(float)
        save_glb(self.glb, v, t, w, tiny()[3])
        data = report_mesh.extract(self.glb)
        p, tri, full = dense(data)
        self.assertTrue(data["reduced"])
        self.assertEqual(data["source_vertices"], n * n)
        self.assertLessEqual(len(p), report_mesh.MAX_VERTICES)
        self.assertGreater(len(p), report_mesh.MAX_VERTICES // 4)
        self.assertLessEqual(len(tri), report_mesh.MAX_TRIANGLES)
        self.assertLess(tri.max(), len(p))
        area = np.linalg.norm(np.cross(p[tri[:, 1]] - p[tri[:, 0]], p[tri[:, 2]] - p[tri[:, 0]]), axis=1).sum() / 2
        self.assertAlmostEqual(area, 2, delta=.06)
        self.assertLess(len(self.report()[1].scripts[0]), 2_000_000)

    def test_hostile_names_cannot_leave_the_page(self):
        v, t, w, _ = tiny()
        save_glb(self.glb, v, t, w, tiny((HOSTILE, HOSTILE + "2"))[3], mesh_name=HOSTILE)
        text, page = self.report()
        self.assertIn('id="skin"', text)
        self.assertNotIn("<script>alert", text)
        self.assertEqual(len(page.scripts), 3)
        data = json.loads(page.scripts[0])
        self.assertEqual([b["name"] for b in data["bones"]], [HOSTILE, HOSTILE + "2"])
        self.assertEqual(data["meshes"], [HOSTILE])

    def test_missing_glb_keeps_the_skeleton_report(self):
        text, page = self.report()
        self.assertNotIn('id="skin"', text)
        self.assertIn('id="skel"', text)
        self.assertEqual(len(page.scripts), 1)

    def test_unreadable_glb_never_breaks_the_report(self):
        v, t, w, bones = tiny()
        save_glb(self.glb, v, t, w, bones)
        good = self.glb.read_bytes()
        size = struct.unpack_from("<I", good, 12)[0]
        doc = json.loads(good[20:20 + size])

        def edited(change):
            d = json.loads(json.dumps(doc))
            change(d)
            s = json.dumps(d).encode()
            s += b" " * (-len(s) % 4)
            return good[:12] + struct.pack("<I4s", len(s), b"JSON") + s + good[20 + size:]

        nan = bytearray(good)
        struct.pack_into("<f", nan, 28 + size, float("nan"))
        cases = [b"", b"glTF", good[:200], good[:-90], b"\xff" * 500, bytes(nan),
                 edited(lambda d: d.pop("skins")),
                 edited(lambda d: d["accessors"][0].update(count=10 ** 9)),
                 edited(lambda d: d["accessors"][0].update(count=-1)),
                 edited(lambda d: d["nodes"][1].update(children=[0])),
                 edited(lambda d: d["skins"][0].update(joints=[0])),
                 edited(lambda d: d["meshes"][0]["primitives"][0]["attributes"].update(POSITION=99))]
        for i, raw in enumerate(cases):
            with self.subTest(i):
                self.glb.write_bytes(raw)
                text, _ = self.report()
                self.assertNotIn('id="skin"', text)
                self.assertIn("Skinned view unavailable", text)
                self.assertIn('id="skel"', text)

    def test_page_is_offline_and_accessible(self):
        save_glb(self.glb, *tiny())
        text, page = self.report()
        self.assertNotRegex(text, r"https?://|\bfetch\(|import\(")
        for part in ('tabindex="0"', "prefers-reduced-motion", "pointerdown", "keydown", 'aria-label="Skinned character'):
            self.assertIn(part, text)
        # WebGL refuses to link when one uniform has different default precision in the two shaders.
        vertex, pixel = (set(re.findall(r"uniform \w+ ([\w,]+);", x)) for x in re.findall(r'_SHADER,"(.*?)"\);', text))
        names = [set(",".join(x).split(",")) for x in (vertex, pixel)]
        self.assertTrue(names[0] and names[1])
        self.assertFalse(names[0] & names[1])

    def test_poses_move_the_expected_joints(self):
        save_glb(self.glb, *body())
        data = report_mesh.extract(self.glb)
        self.assertEqual([p["name"] for p in data["poses"]], ["Arms up", "Squat", "Elbow bend", "Head turn"])
        bones = as_bones(data)
        heads = np.array([b.head for b in bones])
        names = [b.name for b in bones]
        at = names.index
        height = np.ptp(dense(data)[0][:, 2])

        def moved(name):
            parts = next(p["parts"] for p in data["poses"] if p["name"] == name)
            return pose(heads, np.eye(len(bones)), bones, {names[i]: (axis, deg) for i, axis, deg in parts})

        up, squat, bend, turn = map(moved, ("Arms up", "Squat", "Elbow bend", "Head turn"))
        front = data["front"]
        for s in "LR":
            self.assertGreater(up[at("hand." + s)][2], heads[at("neck")][2] + .1 * height)
            self.assertGreater(front * (squat[at("shin." + s)] - heads[at("shin." + s)])[1], .1 * height)
            self.assertGreater(squat[at("foot." + s)][2], heads[at("foot." + s)][2])
            self.assertGreater(front * (bend[at("hand." + s)] - heads[at("hand." + s)])[1], .05 * height)
            np.testing.assert_allclose(bend[at("forearm." + s)], heads[at("forearm." + s)], atol=1e-6)
            np.testing.assert_allclose(turn[at("hand." + s)], heads[at("hand." + s)], atol=1e-6)

    @unittest.skipUnless(shutil.which("node"), "Node is not installed")
    def test_javascript_skinning_matches_python(self):
        save_glb(self.glb, *body())
        _, page = self.report()
        for script in page.scripts[1:]:
            (self.dir / "check.js").write_text(script, encoding="utf-8")
            done = subprocess.run(["node", "--check", str(self.dir / "check.js")], capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stderr)
        data = json.loads(page.scripts[0])
        (self.dir / "data.json").write_text(page.scripts[0], encoding="utf-8")
        maths = re.search(r"// maths start\n(.*)// maths end", page.scripts[2], re.S).group(1)
        (self.dir / "run.js").write_text(maths + """
const d=JSON.parse(require("fs").readFileSync(process.argv[2],"utf8"));
const P=new Float32Array(bytes(d.positions).buffer),J=bytes(d.joints),W=bytes(d.weights),all=[];
for(let k=-1;k<d.poses.length;k++){
 const out=new Float32Array(P.length);
 skin(P,J,W,boneMatrices(d.bones,d.poses,d.poses.map((_,i)=>i===k||k===4?1:0)),out);all.push(Array.from(out));
}
all.push(Array.from(skin(P,J,W,boneMatrices(d.bones,d.poses,[1,.5,1,1]),new Float32Array(P.length))));
process.stdout.write(JSON.stringify(all));
""", encoding="utf-8")
        done = subprocess.run(["node", str(self.dir / "run.js"), str(self.dir / "data.json")], capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        got = [np.array(x).reshape(-1, 3) for x in json.loads(done.stdout)]
        v, _, w = dense(data)
        bones = as_bones(data)
        names = [b.name for b in bones]
        np.testing.assert_allclose(got[0], v, atol=1e-6)
        blends = [[float(i == k) for i in range(4)] for k in range(4)] + [[1, .5, 1, 1]]
        for result, amounts in zip(got[1:], blends):
            changes = {names[i]: (axis, deg * a) for p, a in zip(data["poses"], amounts) for i, axis, deg in p["parts"] if a}
            np.testing.assert_allclose(result, pose(v, w, bones, changes), atol=2e-5)
            self.assertGreater(np.abs(result - v).max(), .03)


if __name__ == "__main__":
    unittest.main()
