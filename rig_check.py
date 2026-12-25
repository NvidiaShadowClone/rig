#!/usr/bin/env python3
"""Check a rigged GLB or glTF file without Blender and say in plain language what is wrong.

    python rig_check.py model.glb [--json out.json] [--strict]

Exit code: 0 clean, 1 problems, 2 unreadable or not fully checkable. Findings have three levels:
problem (wrong or visibly broken), warning (legal but often causes trouble; --strict fails on it) and note.
Standard library only. NumPy was left out: one pass over the vertices is enough and any Python 3.10+ can run this.
Rules follow the Khronos glTF 2.0 specification; the weight sum tolerance is the one used by Khronos glTF-Validator.
"""
import argparse, base64, binascii, json, math, re, statistics, struct, sys
from itertools import product
from pathlib import Path
from urllib.parse import unquote

FORMATS = {5120: ("b", 1, 127), 5121: ("B", 1, 255), 5122: ("h", 2, 32767), 5123: ("H", 2, 65535), 5125: ("I", 4, None), 5126: ("f", 4, None)}
WIDTHS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}
MAX_ZEROS = 5_000_000   # accessor without a buffer: do not let a tiny file ask for endless memory
SUM_VISIBLE = 1e-3      # float weight sums further from 1 than this are a problem, not rounding
SEAM_SHIFT = .01        # share of weight that may differ between copies of a point (8-bit rounding stays below)
BIND_SHIFT = 1e-3       # rest movement between joints, as a share of the mesh size
UNEVEN = 1e-3
IDENTITY = tuple(float(r == c) for r in range(4) for c in range(4))


class Unreadable(Exception):
    """The file, or a part that is needed, cannot be read."""


class Bad(Exception):
    """One broken part. The other checks can go on."""


def show(name):
    text = "".join(c if c.isprintable() else "?" for c in str(name))
    return text if len(text) <= 60 else text[:57] + "..."


def some(names):
    names = list(names)
    return ", ".join(names[:5]) + (f" and {len(names) - 5} more" if len(names) > 5 else "")


def index(value, size, what):
    if type(value) is not int or not 0 <= value < size:
        raise Bad(f"{what} points at number {show(value)}, but the file has {size}")
    return value


def whole(owner, key, default=0):
    value = owner.get(key, default)
    if type(value) is not int or not 0 <= value < 2 ** 53:
        raise Bad(f"{key} is {show(value)}, not a whole number of zero or more")
    return value


def rows(owner, key, kind=dict):
    value = owner.get(key, [])
    if not isinstance(value, list) or not all(type(v) is kind for v in value):
        raise Unreadable(f"The '{key}' list is damaged")
    return value


def part(owner, key):
    value = owner.get(key, {})
    if not isinstance(value, dict):
        raise Bad(f"'{key}' is damaged")
    return value


def numbers(owner, key, default):
    value = owner.get(key, default)
    if not isinstance(value, (list, tuple)) or len(value) != len(default) or any(type(v) not in (int, float) for v in value):
        raise Bad(f"{key} is not a list of {len(default)} numbers")
    try:
        value = tuple(map(float, value))
    except OverflowError:
        value = (math.inf,)
    if not all(map(math.isfinite, value)):
        raise Bad(f"{key} holds a number that is not finite")
    return value


def multiply(a, b):
    return tuple(sum(a[r * 4 + k] * b[k * 4 + c] for k in range(4)) for r in range(4) for c in range(4))


def row_major(m):
    return tuple(m[c * 4 + r] for r in range(4) for c in range(4))


def move(m, p):
    return [m[r * 4] * p[0] + m[r * 4 + 1] * p[1] + m[r * 4 + 2] * p[2] + m[r * 4 + 3] for r in range(3)]


def det3(m):
    return (m[0] * (m[5] * m[10] - m[6] * m[9]) - m[1] * (m[4] * m[10] - m[6] * m[8]) + m[2] * (m[4] * m[9] - m[5] * m[8]))


def column_lengths(m):
    return [math.hypot(m[c], m[4 + c], m[8 + c]) for c in range(3)]


def local(node):
    """Local matrix (row major) and scale of a node."""
    if "matrix" in node:
        m = row_major(numbers(node, "matrix", IDENTITY))
        size = column_lengths(m)
        return m, [-size[0], *size[1:]] if det3(m) < 0 else size
    t, q, s = numbers(node, "translation", (0, 0, 0)), numbers(node, "rotation", (0, 0, 0, 1)), numbers(node, "scale", (1, 1, 1))
    length = math.hypot(*q)
    if abs(length - 1) > .00769:
        raise Bad(f"rotation has length {length:.4g} instead of 1")
    x, y, z, w = (v / length for v in q)
    r = (1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
         2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
         2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y))
    return tuple(v for i in range(3) for v in (*(r[i * 3 + c] * s[c] for c in range(3)), t[i])) + (0., 0., 0., 1.), s


def parse(path):
    """JSON part and GLB binary part of the file."""
    if path.is_dir():
        raise Unreadable("This is a folder, not a GLB or glTF file")
    try:
        data = path.read_bytes()
    except OSError as error:
        raise Unreadable(f"The file cannot be opened: {error.strerror or error}") from None
    blob, note = None, None
    if data[:4] == b"glTF":
        if len(data) < 20:
            raise Unreadable("The GLB file is cut off inside its header")
        version, total, size, kind = struct.unpack_from("<4I", data, 4)
        if version != 2:
            raise Unreadable(f"This is GLB version {version}; only version 2 can be checked")
        if total > len(data):
            raise Unreadable(f"The GLB file is cut off: it should have {total} bytes but has {len(data)}")
        if kind != 0x4E4F534A or 20 + size > total:
            raise Unreadable("The GLB file does not start with a complete JSON part")
        if total < len(data):
            note = f"{len(data) - total} extra bytes follow the end of the GLB data"
        text, at = data[20:20 + size], 20 + size
        if at + 8 <= total:
            size, kind = struct.unpack_from("<2I", data, at)
            if at + 8 + size > total:
                raise Unreadable("The binary part of the GLB file is cut off")
            if kind == 0x4E4942:
                blob = data[at + 8:at + 8 + size]
    else:
        text = data
        if not data.lstrip(b"\xef\xbb\xbf \t\r\n").startswith(b"{"):
            raise Unreadable("This is not a GLB or glTF file")
    try:
        doc = json.loads(text.decode("utf-8-sig"))
    except (ValueError, RecursionError) as error:
        raise Unreadable(f"The JSON part is damaged: {show(error)}") from None
    if not isinstance(doc, dict) or not isinstance(doc.get("asset"), dict):
        raise Unreadable("The JSON part is not a glTF 2.0 document")
    if not str(doc["asset"].get("version")).startswith("2."):
        raise Unreadable(f"This is glTF version {show(doc['asset'].get('version'))}; only version 2 can be checked")
    return doc, blob, note


class Checker:
    def __init__(self, path):
        self.path, self.findings, self.loaded, self.cache = path, [], {}, {}
        self.facts = {"skins": 0, "joints": 0, "skinned_vertices": 0}

    def add(self, level, code, message, where="", count=1):
        found = {"level": level, "code": code, "message": message, "where": where, "count": count}
        if found not in self.findings:
            self.findings.append(found)

    def guard(self, code, where, action, *args):
        """Run one check; a broken part becomes a finding and gives None."""
        try:
            return action(*args)
        except Bad as error:
            self.add("problem", code, f"{where}: {error}", where)
        except Unreadable as error:
            self.add("unreadable", "compressed" if "compress" in str(error) else "missing-data", str(error), where)

    # buffers and accessors
    def buffer(self, number):
        if number not in self.loaded:
            try:
                self.loaded[number] = self.load(number)
            except Unreadable as error:
                self.loaded[number] = error
        if isinstance(self.loaded[number], Unreadable):
            raise self.loaded[number]
        return self.loaded[number]

    def load(self, number):
        item = self.buffers[number]
        if "uri" not in item:
            if number or self.blob is None:
                raise Unreadable(f"Buffer {number} has no data in this file")
            return self.blob
        uri = item["uri"]
        if not isinstance(uri, str):
            raise Unreadable(f"Buffer {number} has a damaged file name")
        if uri.startswith("data:"):
            head, _, body = uri.partition(",")
            try:
                if not head.endswith(";base64"):
                    raise ValueError
                return base64.b64decode(unquote(body), validate=True)
            except (ValueError, binascii.Error):
                raise Unreadable(f"The data embedded in buffer {number} is not valid base64") from None
        name = unquote(uri)
        # Relative files only: nothing is downloaded and no network share or device is touched.
        if re.match(r"[A-Za-z][A-Za-z0-9+.-]*:|[/\\]", name):
            raise Unreadable(f"Buffer {number} is not a file next to the model and is not opened: {show(name)}")
        try:
            return (self.path.parent / name).read_bytes()
        except (OSError, ValueError):
            raise Unreadable(f"The data file '{show(name)}' is missing or cannot be opened; keep it next to the model") from None

    def raw(self, view_number, offset, count, component, width, size=None, where="buffer view"):
        """Bytes of `count` elements, laid out every `step` bytes."""
        view = self.views[index(view_number, len(self.views), where)]
        extensions = part(view, "extensions")
        if any("meshopt" in str(name) for name in extensions):
            raise Unreadable("The mesh data is compressed (meshopt), so it cannot be checked; export without compression")
        size = size or FORMATS[component][1] * width
        step = whole(view, "byteStride", size)
        if step < size:
            raise Bad(f"byteStride {step} is smaller than one element ({size} bytes)")
        start, length = whole(view, "byteOffset"), whole(view, "byteLength", None)
        data = self.buffer(index(view.get("buffer"), len(self.buffers), "buffer view"))
        if start + length > len(data):
            raise Bad(f"its data ends at byte {start + length}, but the buffer has only {len(data)} bytes")
        if count and offset + step * (count - 1) + size > length:
            raise Bad(f"{count} elements do not fit in the {length} bytes set aside for them")
        return data, start + offset, step, size

    def layout(self, number):
        """Validated accessor head; also proves that its data lies inside the buffer."""
        acc = self.accessors[index(number, len(self.accessors), "accessor")]
        component, kind = acc.get("componentType"), acc.get("type")
        if type(component) is not int or component not in FORMATS or type(kind) is not str or kind not in WIDTHS:
            raise Bad(f"unknown data type {show(component)} {show(kind)}")
        count, width = whole(acc, "count", None), WIDTHS[kind]
        unit = FORMATS[component][1]
        # Matrix columns start on 4-byte boundaries.
        side = int(kind[3]) if kind.startswith("MAT") else 0
        size = side * ((side * unit + 3) // 4 * 4) if side else width * unit
        spot = None
        if "bufferView" in acc:
            spot = self.raw(acc["bufferView"], whole(acc, "byteOffset"), count, component, width, size)
        elif count > MAX_ZEROS:
            raise Bad(f"it asks for {count} elements but has no data")
        return acc, component, width, count, spot

    def read(self, number):
        """Rows of an accessor as tuples; normalised integers become 0..1 floats."""
        acc, component, width, count, spot = self.layout(number)
        if number in self.cache:
            return self.cache[number]
        if acc["type"] in ("MAT2", "MAT3"):
            raise Bad("a 2x2 or 3x3 matrix is not expected here")
        letter, _, top = FORMATS[component]

        def unpack(spot, count, width, letter):
            data, start, step, size = spot
            gap = step - size
            chunk = data[start:start + step * (count - 1) + size] + bytes(gap) if count else b""
            return list(struct.iter_unpack(f"<{width}{letter}{gap}x", chunk))
        values = unpack(spot, count, width, letter) if spot else [(0,) * width] * count
        if "sparse" in acc:
            sparse = part(acc, "sparse")
            places, fresh, changed = part(sparse, "indices"), part(sparse, "values"), whole(sparse, "count", None)
            if places.get("componentType") not in (5121, 5123, 5125) or not 0 < changed <= count:
                raise Bad("its sparse part is damaged")
            form = places["componentType"]
            at = [i for i, in unpack(self.raw(places.get("bufferView"), whole(places, "byteOffset"), changed, form, 1), changed, 1, FORMATS[form][0])]
            if at[-1] >= count or any(a >= b for a, b in zip(at, at[1:])):
                raise Bad("its sparse indices are out of range or not in rising order")
            for i, row in zip(at, unpack(self.raw(fresh.get("bufferView"), whole(fresh, "byteOffset"), changed, component, width), changed, width, letter)):
                values[i] = row
        if letter == "f":
            if not all(map(math.isfinite, (v for row in values for v in row))):
                raise Bad("it holds numbers that are not finite (NaN or infinity)")
        elif acc.get("normalized") is True and top:
            values = [tuple(max(v / top, -1.) for v in row) for row in values]
        self.cache[number] = values
        return values

    # skeleton
    def label(self, number):
        name = self.nodes[number].get("name")
        return show(name) if isinstance(name, str) and name else f"node {number}"

    def ancestors(self, number):
        """The node and its parents, root last. Empty when the parents form a loop."""
        line, seen = [], set()
        while number is not None:
            if number in seen:
                return []
            seen.add(number); line.append(number); number = self.parent.get(number)
        return line

    def tree(self):
        self.parent, broken = {}, []
        for i, node in enumerate(self.nodes):
            children = node.get("children", [])
            if not isinstance(children, list):
                raise Unreadable("The node tree is damaged")
            for child in children:
                try:
                    index(child, len(self.nodes), f"a child of {self.label(i)}")
                except Bad as error:
                    broken.append(str(error)); continue
                if child in self.parent:
                    broken.append(f"{self.label(child)} has two parents")
                else:
                    self.parent[child] = i
        clear = set()
        for i in range(len(self.nodes)):
            line, seen, at = [], set(), i
            while at is not None and at not in clear and at not in seen:
                seen.add(at); line.append(at); at = self.parent.get(at)
            if at in seen:
                broken.append(f"{self.label(at)} is its own ancestor")
            clear.update(line)
        if broken:
            self.add("problem", "node-tree", f"The node tree is broken: {some(broken)}", "nodes", len(broken))

    def pose_of(self, number):
        """Global matrix of a node from the transforms stored in the file."""
        total = IDENTITY
        for i in self.ancestors(number):
            total = multiply(self.locals[i][0], total)
        return total

    def skeleton(self, number, skin):
        where = f"skin {number}"
        listed, joints = rows(skin, "joints", int), []
        if not listed:
            raise Bad("it lists no joints")
        for joint in listed:
            joints.append(index(joint, len(self.nodes), "a joint"))
        self.joints[number] = joints
        if len(set(joints)) < len(joints):
            self.add("problem", "bad-joint", f"{where} lists the same joint more than once", where, len(joints) - len(set(joints)))
        names = {}
        for joint in dict.fromkeys(joints):
            names.setdefault(self.label(joint), []).append(joint)
        twins = [name for name, users in names.items() if len(users) > 1]
        if twins:
            self.add("warning", "duplicate-joint-names", f"Several joints share a name: {some(twins)}. Tools that match bones by name, "
                     "such as animation retargeting, can pick the wrong one", where, len(twins))
        lines = [self.ancestors(j) for j in joints]
        if not all(lines):
            return  # a loop, already reported
        shared = set(lines[0]).intersection(*lines)
        if not shared:
            self.add("problem", "no-common-root", f"The joints of {where} do not hang under one common root", where)
        elif "skeleton" in skin and skin["skeleton"] not in list(shared):
            self.add("problem", "bad-skeleton-root", f"The 'skeleton' root of {where} is not above all of its joints", where)
        needed = list(dict.fromkeys(i for line in lines for i in line))
        for i in needed:
            if i not in self.locals:
                self.locals[i] = self.guard("bad-transform", self.label(i), local, self.nodes[i])
        self.scales([i for i in needed if self.locals[i]], set(joints), where)
        matrices = self.guard("bind-matrices", where, self.bind_matrices, skin, joints)
        if matrices and all(self.locals[i] for i in needed):
            self.rest[number] = [multiply(self.pose_of(j), m) for j, m in zip(joints, matrices)]

    def scales(self, nodes, joints, where):
        kinds = {"zero-scale": [], "negative-scale": [], "non-uniform-scale": []}
        for i in nodes:
            scale = self.locals[i][1]
            size = [abs(s) for s in scale]
            name = self.label(i) + ("" if i in joints else " (parent of the joints)")
            if min(size) == 0:
                kinds["zero-scale"].append(name); continue
            if min(scale) < 0:
                kinds["negative-scale"].append(name)
            if max(size) - min(size) > UNEVEN * max(size):
                kinds["non-uniform-scale"].append(name)
        for code, effect in (("zero-scale", "Zero scale flattens the mesh around"),
                             ("negative-scale", "Negative (mirrored) scale can turn faces inside out on"),
                             ("non-uniform-scale", "Uneven scale shears child bones when they rotate; found on")):
            if kinds[code]:
                self.add("warning", code, f"{effect}: {some(kinds[code])}", where, len(kinds[code]))

    def bind_matrices(self, skin, joints):
        if "inverseBindMatrices" not in skin:
            return [IDENTITY] * len(joints)
        number = skin["inverseBindMatrices"]
        acc, component, _, count, _ = self.layout(number)
        if acc["type"] != "MAT4" or component != 5126:
            raise Bad("the inverse bind matrices are not 4x4 float matrices")
        if count < len(joints):
            raise Bad(f"there are {count} inverse bind matrices for {len(joints)} joints")
        found, broken = [row_major(m) for m in self.read(number)[:len(joints)]], []
        for joint, m in zip(joints, found):
            if m[12:] != (0, 0, 0, 1) or abs(det3(m)) <= 1e-6 * math.prod(column_lengths(m)):
                broken.append(self.label(joint))
        if broken:
            raise Bad(f"the inverse bind matrix is not a usable transform for {some(broken)}")
        return found

    def bind_pose(self, number, box):
        """At rest every joint should move the mesh alike; a joint that does not was posed or has a wrong matrix."""
        rest = self.rest[number]
        usual = [statistics.median_low(column) for column in zip(*rest)]
        corners = list(product(*zip(*box)))
        base = [move(usual, c) for c in corners]
        size = max(math.dist(base[0], p) for p in base)
        if not all(map(math.isfinite, (v for m in rest for v in m))) or not 0 < size < math.inf:
            return
        shift = {j: max(math.dist(move(m, c), p) for c, p in zip(corners, base)) / size for j, m in zip(self.joints[number], rest)}
        off = sorted((j for j in shift if shift[j] > BIND_SHIFT), key=shift.get, reverse=True)
        if off:
            self.add("warning", "bind-pose", f"The inverse bind matrices do not match the node transforms for {some(map(self.label, off))} "
                     f"(largest difference {shift[off[0]]:.1%} of the mesh size). The file was saved in a pose or the matrices are wrong",
                     f"skin {number}", len(off))

    # weights
    def influences(self, at, joint_count, where):
        """Per vertex list of (joint, weight) over all sets, after checking the accessors."""
        sets = sorted(int(m[1]) for m in (re.fullmatch(r"JOINTS_(\d{1,3})", k) for k in at) if m)
        other = sorted(int(m[1]) for m in (re.fullmatch(r"WEIGHTS_(\d{1,3})", k) for k in at) if m)
        if sets != other or sets != list(range(len(sets))):
            self.add("problem", "weight-sets", f"{where}: JOINTS and WEIGHTS sets do not pair up as 0, 1, 2...", where)
        sets = [n for n in sets if n in other]
        if not sets:
            self.add("problem", "no-weights", f"{where} belongs to a skinned object but has no joint weights, so it will not follow the skeleton", where)
            return None
        points = self.read(at.get("POSITION"))
        if points and len(points[0]) != 3:
            raise Bad("POSITION does not hold 3D points")
        merged, exact, scale = [()] * len(points), True, {5121: 257, 5123: 1}
        for n in sets:
            joints, weights = at[f"JOINTS_{n}"], at[f"WEIGHTS_{n}"]
            j_acc, j_type, j_width, j_count, _ = self.layout(joints)
            w_acc, w_type, w_width, w_count, _ = self.layout(weights)
            if j_acc["type"] != "VEC4" or j_type not in (5121, 5123) or j_acc.get("normalized"):
                raise Bad(f"JOINTS_{n} must hold four plain 8 or 16 bit whole numbers per vertex")
            if w_acc["type"] != "VEC4" or not (w_type == 5126 or w_type in scale and w_acc.get("normalized") is True):
                raise Bad(f"WEIGHTS_{n} must hold four floats or normalised 8 or 16 bit numbers per vertex")
            if not len(points) == j_count == w_count:
                raise Bad(f"POSITION, JOINTS_{n} and WEIGHTS_{n} have different vertex counts")
            exact &= w_type in scale
            merged = [old + tuple(zip(j, w)) for old, j, w in zip(merged, self.read(joints), self.read(weights))]
        bad = {"joint-out-of-range": [], "negative-weight": [], "repeated-joint": [], "unweighted-vertices": [], "weight-sum": [], "weight-sum-rounding": []}
        many, lost, worst, clean = 0, 0., 0., []
        for i, vertex in enumerate(merged):
            used = [(j, w) for j, w in vertex if w]
            clean.append(used)
            if any(j >= joint_count for j, _ in vertex):
                bad["joint-out-of-range"].append(i)
            if not used:
                bad["unweighted-vertices"].append(i); continue
            if any(w < 0 for _, w in used):
                bad["negative-weight"].append(i)
            if len({j for j, _ in used}) < len(used):
                bad["repeated-joint"].append(i)
            miss = abs(math.fsum(w for _, w in used) - 1)
            # Integer weights must add up exactly; floats may round once per influence.
            if miss > (1e-9 if exact else 2e-7 * len(used)):
                bad["weight-sum" if exact or miss > SUM_VISIBLE else "weight-sum-rounding"].append(i)
                worst = max(worst, miss)
            if len(used) > 4:
                many += 1
                lost = max(lost, math.fsum(sorted((w for _, w in used), reverse=True)[4:]))
        texts = {"joint-out-of-range": f"refer to a joint that does not exist (the skin has {joint_count})",
                 "negative-weight": "have a negative weight", "repeated-joint": "list the same joint twice",
                 "unweighted-vertices": "have no weight at all and will not follow any bone",
                 "weight-sum": f"have weights that do not add up to 1 (worst error {worst:.2g})",
                 "weight-sum-rounding": f"have weights that miss a sum of 1 by a small rounding error (worst {worst:.2g}); strict validators reject this"}
        for code, hits in bad.items():
            if hits:
                self.add("warning" if code == "weight-sum-rounding" else "problem", code,
                         f"{where}: {len(hits)} of {len(points)} vertices {texts[code]}; first is vertex {hits[0]}", where, len(hits))
        if many:
            self.add("warning", "over-4-influences", f"{where}: {many} vertices use more than 4 joints. Software that reads only the first set "
                     f"(JOINTS_0) or cuts to 4 will deform them differently; up to {lost:.1%} of a vertex's weight is outside its top 4", where, many)
        elif len(sets) > 1:
            self.add("note", "extra-weight-sets", f"{where} stores {len(sets)} weight sets although no vertex needs more than 4 joints", where)
        return points, clean

    def surface(self, mesh_number, skin_number):
        """Check every primitive of one skinned mesh, then the copies of each point."""
        where, joints = f"mesh {mesh_number}", self.joints[skin_number]
        copies, seen, lows, highs = {}, set(), [], []
        for n, prim in enumerate(rows(self.meshes[mesh_number], "primitives")):
            place = f"{where} part {n}"
            if "KHR_draco_mesh_compression" in (prim.get("extensions") or ()):
                self.add("unreadable", "compressed", f"{place} is compressed (Draco), so its weights cannot be checked; export without compression", place)
                continue
            at = self.guard("bad-accessor", place, part, prim, "attributes")
            key = json.dumps(at, sort_keys=True)
            if at is None or key in seen:
                continue
            seen.add(key)
            result = self.guard("bad-accessor", place, self.influences, at, len(joints), place)
            if not result or not result[0]:
                continue
            points, weights = result
            self.facts["skinned_vertices"] += len(points)
            lows.append([min(c) for c in zip(*points)]); highs.append([max(c) for c in zip(*points)])
            for point, used in zip(points, weights):
                self.used[skin_number].update(j for j, _ in used)
                copies.setdefault(point, []).append(used)
        torn, worst = 0, 0.
        for group in copies.values():
            tables = [dict(t) for t in {tuple(sorted(used)) for used in group if used}] if len(group) > 1 else ()
            if len(tables) < 2:
                continue
            # Half the summed difference is the share of weight that sits on other joints. The spread per
            # joint covers all copies in one pass and equals that share when there are two.
            keys = {j for t in tables for j in t}
            shift = sum(max(t.get(j, 0) for t in tables) - min(t.get(j, 0) for t in tables) for j in keys) / 2
            if shift > SEAM_SHIFT:
                torn, worst = torn + 1, max(worst, min(shift, 1.))
        if torn:
            self.add("problem", "seam-weights", f"{where}: at {torn} points, vertices in the same place have different weights (up to {worst:.0%} apart). "
                     "The surface will tear open there when posed, unless these are separate parts that only touch", where, torn)
        if lows:
            old = self.boxes.get(skin_number)
            if old:
                lows.append(old[0]); highs.append(old[1])
            self.boxes[skin_number] = [min(c) for c in zip(*lows)], [max(c) for c in zip(*highs)]

    def animations(self):
        for n, clip in enumerate(rows(self.doc, "animations")):
            name = f"animation '{show(clip['name'])}'" if clip.get("name") else f"animation {n}"
            samplers, missing, empty = rows(clip, "samplers"), [], 0
            for c, channel in enumerate(rows(clip, "channels")):
                target = self.guard("animation-target", f"{name} channel {c}", part, channel, "target")
                if target is None:
                    continue
                if "node" in target:
                    if type(target["node"]) is not int or not 0 <= target["node"] < len(self.nodes):
                        missing.append(show(target["node"]))
                elif "extensions" not in target:
                    empty += 1
                self.guard("animation-sampler", f"{name} channel {c}", index, channel.get("sampler"), len(samplers), "its sampler")
            for s, sampler in enumerate(samplers):
                for key in ("input", "output"):
                    self.guard("animation-sampler", f"{name} sampler {s}", index, sampler.get(key), len(self.accessors), key)
            if missing:
                self.add("problem", "animation-target", f"{name}: {len(missing)} channels move nodes that do not exist (node {some(dict.fromkeys(missing))}; "
                         f"the file has {len(self.nodes)})", name, len(missing))
            if empty:
                self.add("warning", "animation-target", f"{name}: {empty} channels name no node, so they do nothing", name, empty)

    def run(self):
        self.doc, self.blob, note = parse(self.path)
        if note:
            self.add("warning", "trailing-data", note)
        self.buffers, self.views, self.accessors, self.nodes, self.meshes, skins = (
            rows(self.doc, key) for key in ("buffers", "bufferViews", "accessors", "nodes", "meshes", "skins"))
        self.locals, self.joints, self.rest, self.used, self.boxes = {}, {}, {}, {}, {}
        for i in range(len(self.accessors)):
            self.guard("bad-accessor", f"accessor {i}", self.layout, i)
        self.tree()
        self.facts["skins"] = len(skins)
        for i, skin in enumerate(skins):
            self.guard("bad-joint", f"skin {i}", self.skeleton, i, skin)
        self.facts["joints"] = len({j for joints in self.joints.values() for j in joints})
        pairs, loose = {}, []
        for i, node in enumerate(self.nodes):
            if "mesh" not in node:
                if "skin" in node:
                    self.add("warning", "bad-skin", f"{self.label(i)} has a skin but no mesh", f"node {i}")
                continue
            mesh = self.guard("bad-mesh", self.label(i), index, node["mesh"], len(self.meshes), "its mesh")
            if mesh is None:
                continue
            if "skin" not in node:
                if any("JOINTS_0" in (p.get("attributes") or ()) for p in rows(self.meshes[mesh], "primitives")):
                    loose.append(self.label(i))
                continue
            skin = self.guard("bad-skin", self.label(i), index, node["skin"], len(skins), "its skin")
            if skin in self.joints:
                pairs[mesh, skin] = True
        if loose:
            self.add("warning", "weights-without-skin", f"These objects have weights but no skin, so they stay still: {some(loose)}", "nodes", len(loose))
        if not skins:
            self.add("problem", "no-skin", "There is no skin in this file: the model is not rigged")
        self.used = {skin: set() for _, skin in pairs}
        for mesh, skin in pairs:
            self.surface(mesh, skin)
        for skin, joints in self.joints.items():
            if skin not in self.used:
                self.add("warning", "unused-skin", f"skin {skin} is not used by any object", f"skin {skin}")
                continue
            idle = [self.label(j) for i, j in enumerate(joints) if i not in self.used[skin]]
            if idle and skin in self.boxes:
                self.add("note", "unused-joints", f"No vertex follows {len(idle)} of the {len(joints)} joints in skin {skin}: {some(idle)}. "
                         "This is normal for root and helper bones", f"skin {skin}", len(idle))
            if skin in self.rest and skin in self.boxes:
                self.bind_pose(skin, self.boxes[skin])
        if len(skins) > 1:
            same = len({frozenset(j) for j in self.joints.values()}) == 1
            self.add("note" if same else "warning", "several-skins", f"The file has {len(skins)} skins " + (
                "that share the same joints" if same else "with different joints; some tools import these as separate skeletons"), "skins", len(skins))
        self.animations()


def check_file(path, strict=False):
    """Report for one file as a plain dictionary. Never raises for a damaged file."""
    checker = Checker(Path(path))
    try:
        checker.run()
    except (Unreadable, Bad) as error:
        checker.add("unreadable", "unreadable", str(error))
    except MemoryError:
        checker.add("unreadable", "unreadable", "The file needs more memory than is free")
    except Exception as error:  # last resort: a user must never see a traceback
        checker.add("unreadable", "internal", f"The file is damaged in a way this checker does not understand ({type(error).__name__})")
    levels = ("unreadable", "problem", "warning", "note")
    checker.findings.sort(key=lambda f: levels.index(f["level"]))
    seen = {f["level"] for f in checker.findings}
    code = 2 if "unreadable" in seen else 1 if "problem" in seen or strict and "warning" in seen else 0
    return {"file": str(path), "result": ("clean", "problems", "unreadable")[code], "exit_code": code, "strict": strict,
            **checker.facts, "findings": checker.findings}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Check a rigged GLB or glTF file without Blender.",
                                     epilog="Exit code: 0 clean, 1 problems, 2 unreadable or not fully checkable.")
    parser.add_argument("model", type=Path)
    parser.add_argument("--json", type=Path, metavar="FILE", help="also write the report as JSON")
    parser.add_argument("--strict", action="store_true", help="treat warnings as problems")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    report = check_file(args.model, args.strict)
    print(f"{show(args.model.name)}: {report['skins']} skins, {report['joints']} joints, {report['skinned_vertices']} skinned vertices")
    for found in report["findings"]:
        print(f"  {found['level'].upper()}: {found['message']} [{found['code']}]")
    counts = {level: sum(f["level"] == level for f in report["findings"]) for level in ("problem", "warning", "note")}
    print(f"{report['result'].upper()} ({counts['problem']} problems, {counts['warning']} warnings, {counts['note']} notes)")
    if args.json:
        try:
            if args.json.resolve() == args.model.resolve():
                raise OSError("that is the model itself")
            args.json.write_text(json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
        except OSError as error:
            print(f"The JSON report could not be written: {error.strerror or error}", file=sys.stderr)
            return 2
    return report["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
