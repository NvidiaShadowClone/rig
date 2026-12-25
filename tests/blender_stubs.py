"""Stand-ins for bpy and mathutils, for engine tests outside Blender."""
import sys, types
from pathlib import Path
from unittest.mock import MagicMock
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "engine"), str(ROOT / "tests")]


class Vector(np.ndarray):
    def __new__(cls, x): return np.asarray(x, float).view(cls)
    x = property(lambda s: float(s[0]))
    y = property(lambda s: float(s[1]))
    z = property(lambda s: float(s[2]))
    length = property(lambda s: float(np.linalg.norm(s)))
    def normalized(self): return self / self.length
    def dot(self, o): return float(np.dot(np.asarray(self), np.asarray(o)))
    def cross(self, o): return Vector(np.cross(self, o))
    def copy(self): return Vector(np.array(self))


class BoxTree:
    """Triangle pairs whose bounding boxes touch, in place of exact BVH hits."""
    @classmethod
    def FromPolygons(cls, v, polygons, **kw):
        tree = cls()
        p = np.array(v)[np.array(polygons)]
        tree.lo, tree.hi = p.min(1), p.max(1)
        return tree

    def overlap(self, o):
        hit = (self.lo[:, None] <= o.hi[None]).all(2) & (self.hi[:, None] >= o.lo[None]).all(2)
        return [tuple(x) for x in np.argwhere(hit).tolist()]


def install():
    if "bpy" in sys.modules: return sys.modules["bpy"]
    bpy = MagicMock()
    bpy.types.Operator = bpy.types.Panel = object
    math = types.ModuleType("mathutils")
    math.Vector, math.Matrix, math.Quaternion = Vector, MagicMock(), MagicMock()
    bvh, kd = types.ModuleType("mathutils.bvhtree"), types.ModuleType("mathutils.kdtree")
    bvh.BVHTree, kd.KDTree = BoxTree, MagicMock()
    sys.modules.update({"bpy": bpy, "bpy.props": bpy.props, "bpy_extras": MagicMock(), "mathutils": math,
                        "mathutils.bvhtree": bvh, "mathutils.kdtree": kd})
    return bpy
