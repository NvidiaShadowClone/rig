"""Optional twist bones: one leaf per limb segment that carries half of its turn.

Linear skinning averages matrices, so a joint that turns by a loses radius
down to cos(a/2) where two bones share the skin. A leaf halfway through the turn
splits one large step into two small ones. Separating bend from twist weights
follows Kavan and Sorkine 2012, Elasticity-Inspired Deformers. The gradient here
is our own rule. NumPy only.
"""
from dataclasses import replace
import numpy as np

# Limb, the bone whose turn along the limb is read, and the share the leaf adds.
# The upper leaves inherit the full turn of their limb and give half of it back.
SEGMENTS = (("upper_arm", "upper_arm", -.5), ("forearm", "hand", .5),
            ("thigh", "thigh", -.5), ("shin", "foot", .5))
DRIVEN = tuple((f"{limb}_twist.{s}", f"{limb}.{s}", f"{source}.{s}", factor)
               for s in ("L", "R") for limb, source, factor in SEGMENTS)
LEAVES = {d[0] for d in DRIVEN}
MAX_INFLUENCES = 4
NOTE = ("Twist bones: character.blend turns them with constraints. FBX and GLB hold only the bones and weights, "
        "so the game engine must drive them: +0.5 of the hand or foot turn for forearm and shin, "
        "-0.5 of the limb's own turn for upper arm and thigh. Undriven, they simply follow the limb.")


def _present(bones):
    names = {b.name for b in bones}
    return [d for d in DRIVEN if d[1] in names and d[2] in names]


def extend(bones):
    """Append the leaves. Existing bones keep their order, position and parent."""
    table = {b.name: b for b in bones}
    leaves = []
    for name, limb, _, _ in _present(bones):
        b = table[limb]
        axis = b.tail - b.head
        leaves.append(replace(b, name=name, parent=limb, head=b.head + .5 * axis, tail=b.head + .75 * axis))
    if not leaves:
        raise ValueError("No arm or leg bones to twist")
    return list(bones) + leaves


def split(w, v, bones):
    """Share each limb's weight with its leaf. w has one column per bone, leaves included.

    A leaf at rest moves with its limb, so rest and bend poses do not change.
    """
    w = w.copy()
    column = {b.name: i for i, b in enumerate(bones)}
    pairs = []
    for leaf, limb, _, factor in _present(bones):
        i, j = column[limb], column[leaf]
        axis = bones[i].tail - bones[i].head
        t = np.clip((v - bones[i].head) @ axis / (axis @ axis), 0, 1)
        s = t * t * (3 - 2 * t)
        if factor < 0:
            s = 1 - s
        total = w[:, i] + w[:, j]
        part = (total * s).astype(w.dtype)
        # Parts too small to matter would only use up an influence.
        part[part < 1e-4] = 0
        whole = total - part < 1e-4
        part[whole] = total[whole]
        w[:, j], w[:, i] = part, total - part
        pairs.append((i, j))
    # Merging a leaf with its own limb keeps the influence limit and the bend shape.
    rows = np.flatnonzero((w > 0).sum(axis=1) > MAX_INFLUENCES)
    pairs = np.array(pairs)
    while len(rows):
        both = np.stack([w[rows][:, pairs[:, 0]], w[rows][:, pairs[:, 1]]])
        smaller = both.min(axis=0)
        smaller[smaller <= 0] = np.inf
        k = smaller.argmin(axis=1)
        r = np.arange(len(rows))
        if not np.isfinite(smaller[r, k]).all():
            raise ValueError("Weights had too many influences before the twist split")
        leaf_wins = both[1, r, k] > both[0, r, k]
        keep = pairs[k, leaf_wins.astype(int)]
        drop = pairs[k, 1 - leaf_wins.astype(int)]
        w[rows, keep] += w[rows, drop]
        w[rows, drop] = 0
        rows = rows[(w[rows] > 0).sum(axis=1) > MAX_INFLUENCES]
    return w


def engine_name(base, target):
    """Name of a leaf in an engine preset, from the converted name of its limb."""
    return base[:-2] + "_twist_01" + base[-2:] if target == "Unreal" else base + "Twist"
