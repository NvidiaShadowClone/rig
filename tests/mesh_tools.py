"""Mesh helpers for tests that run without Blender. NumPy only."""
import json, struct, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine"))


def load_glb(path):
    """First primitive of a GLB, converted to Blender's Z-up axes."""
    data = Path(path).read_bytes()
    size = struct.unpack_from("<I", data, 12)[0]
    doc = json.loads(data[20:20 + size])
    blob = data[28 + size:]
    prim = doc["meshes"][0]["primitives"][0]

    def read(index, width):
        acc = doc["accessors"][index]
        view = doc["bufferViews"][acc["bufferView"]]
        kind = {5126: np.float32, 5123: np.uint16, 5125: np.uint32}[acc["componentType"]]
        start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
        return np.frombuffer(blob, kind, acc["count"] * width, start)

    v = read(prim["attributes"]["POSITION"], 3).reshape(-1, 3).astype(float)
    t = read(prim["indices"], 1).reshape(-1, 3).astype(np.int64)
    return np.stack([v[:, 0], -v[:, 2], v[:, 1]], axis=1), t


def edges_of(t):
    return np.unique(np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1), axis=0)


def split_seams(v, t, island):
    """Give each UV island its own copy of shared vertices, as Blender's GLB importer does.

    Returns vertices, triangles and the original index of every new vertex.
    """
    corners = np.stack([t.ravel(), np.repeat(island, 3)], axis=1)
    pairs, inverse = np.unique(corners, axis=0, return_inverse=True)
    return v[pairs[:, 0]], inverse.reshape(-1, 3), pairs[:, 0]


def body_islands(v, t, bones):
    """A typical character unwrap: front and back torso, separate arms and legs."""
    at = {b.name: b.head for b in bones}
    centre = np.median(v[:, 0])
    c = v[t].mean(axis=1)
    x = c[:, 0] - centre
    side = 1 + (x > 0)
    arm = np.abs(x) > abs(at["upper_arm.L"][0] - centre)
    leg = c[:, 2] < at["thigh.L"][2]
    return (c[:, 1] > np.median(v[:, 1])) + 2 * arm * side + 6 * leg * side


def _rotation(axis, degrees):
    x, y, z = np.asarray(axis, float) / np.linalg.norm(axis)
    a = np.radians(degrees)
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * k @ k


def pose(v, w, bones, changes):
    """Linear blend skinning. changes maps bone name to (world axis, degrees)."""
    done = {}

    def matrix(name):
        if name not in done:
            b = table[name]
            r = _rotation(*changes[name]) if name in changes else np.eye(3)
            move = b.head - r @ b.head
            if b.parent:
                pr, pt = matrix(b.parent)
                r, move = pr @ r, pr @ move + pt
            done[name] = r, move
        return done[name]

    table = {b.name: b for b in bones}
    out = np.zeros_like(v)
    for i, b in enumerate(bones):
        r, move = matrix(b.name)
        out += w[:, i, None] * (v @ r.T + move)
    return out


def widest_crack(posed, origin):
    """Largest distance between copies of one original vertex."""
    n = origin.max() + 1
    lo, hi = np.full((n, 3), np.inf), np.full((n, 3), -np.inf)
    np.minimum.at(lo, origin, posed)
    np.maximum.at(hi, origin, posed)
    return float(np.linalg.norm(hi - lo, axis=1).max())


def lowered_arms(v, w, bones, degrees=41):
    """Turn the A-pose mannequin into an arms-down body."""
    return pose(v, w, bones, {"upper_arm.L": ((0, 1, 0), degrees), "upper_arm.R": ((0, 1, 0), -degrees)})
