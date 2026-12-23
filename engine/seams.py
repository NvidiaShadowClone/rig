"""Solve weights on a closed surface when an importer has split vertices at seams.

glTF stores one vertex per UV or normal, so Blender imports a seam as an open
border. Copies must share weights or the skin tears there when posed. Only the
weight arrays are joined; the exported mesh keeps its vertices, UVs and normals.
"""
import numpy as np


class Weld:
    def __init__(self, v):
        # Exact positions only: importers write identical coordinates for copies,
        # while a tolerance could join lips, fingers or layered clothing.
        # Adding zero turns -0.0 into 0.0.
        _, first, inverse = np.unique(np.asarray(v) + 0., axis=0, return_index=True, return_inverse=True)
        order = np.argsort(first)
        rank = np.empty_like(order)
        rank[order] = np.arange(len(order))
        self.first = first[order]
        self.inverse = rank[inverse.ravel()]
        self.split = len(self.inverse) - len(self.first)

    def vertices(self, values):
        """One row per joined vertex."""
        return values[self.first] if self.split else values

    def expand(self, values):
        """One row per original vertex."""
        return values[self.inverse] if self.split else values

    def edges(self, e):
        """Joined edges, and the joined edge for each original edge (-1 if it collapsed)."""
        if not self.split:
            return e, np.arange(len(e))
        joined = np.sort(self.inverse[e], axis=1)
        keep = joined[:, 0] != joined[:, 1]
        unique, inverse = np.unique(joined[keep], axis=0, return_inverse=True)
        lookup = np.full(len(e), -1)
        lookup[keep] = inverse.ravel()
        return unique, lookup

    def triangles(self, t):
        """Original indices, but copies of a vertex all use the same one."""
        return self.first[self.inverse[t]] if self.split else t

    def peak(self, values):
        """Largest value among the copies of each joined vertex."""
        return _peak(values, self.inverse, len(self.first))

    def mismatch(self, w):
        """Largest weight difference between copies. Anything above zero can tear."""
        if not self.split:
            return 0.
        return float(np.abs(w - w[self.first[self.inverse]]).max())


def edge_peak(values, lookup, count):
    """Largest value among the original edges behind each joined edge."""
    keep = lookup >= 0
    return _peak(values[keep], lookup[keep], count)


def _peak(values, index, count):
    out = np.zeros(count, values.dtype)
    np.maximum.at(out, index, values)
    return out


weld = Weld
