"""Measured height, real-world scaling and ground placement (NumPy only).

The model must already be upright, Z up. One 4x4 matrix with a uniform scale and
a translation moves every mesh, bone and marker, so nothing drifts apart.
"""
from dataclasses import replace
import numpy as np
from fit import FitError

USUAL=(.3,4.)
LIMIT=100.

def check_height(value):
    if value is None:return None
    try:height=float(value)
    except (TypeError,ValueError):height=float("nan")
    if not 0<height<=LIMIT:raise FitError(f"Height must be more than 0 and at most {LIMIT:g} metres, not {value}")
    return height

def refuse_rigged(height,ground):
    if height is not None or ground:
        raise FitError("This model already has a skeleton. Height and ground placement work on unrigged models only; remove --height and --ground to keep its original rig.")

def measure(body,meshes=None):
    """Height and centre come from the body, the lowest point from every mesh, so shoes count."""
    lo,hi=body.min(0),body.max(0);center=(lo+hi)/2
    return {"height":float(hi[2]-lo[2]),"lowest_point":float(min(v[:,2].min() for v in (meshes or [body]))),
            "center":[float(center[0]),float(center[1])],"center_offset":float(np.hypot(*center[:2]))}

def warning(height,rigged=False):
    if USUAL[0]<=height<=USUAL[1]:return None
    return f"The model is {height:.3g} metres tall, which is unusual for a character. "+(
        "Its original rig and size are kept." if rigged else "Use --height to set a real-world size.")

def solve_matrix(stats,height=None,ground=False):
    m=np.eye(4)
    if height is not None:m[:3,:3]*=height/stats["height"]
    if ground:m[:3,3]=-m[0,0]*np.array([*stats["center"],stats["lowest_point"]])
    return m

def apply(m,points):
    return np.asarray(points,float)@m[:3,:3].T+m[:3,3]

def move_bones(m,bones):
    return [replace(b,head=apply(m,b.head),tail=apply(m,b.tail)) for b in bones]

def move_notes(m,notes):
    """Restate the fit notes that hold lengths or positions."""
    scale=float(m[0,0]);notes=dict(notes,height=notes["height"]*scale)
    if "hands" in notes:
        sides=[]
        for side in notes["hands"]["sides"]:
            side=dict(side)
            for key in ("wrist","knuckle_center"):
                if key in side:side[key]=apply(m,side[key]).tolist()
            if "track_start_end" in side:side["track_start_end"]=[[x*scale for x in pair] for pair in side["track_start_end"]]
            sides.append(side)
        notes["hands"]=dict(notes["hands"],sides=sides)
    return notes

def describe(body,meshes,height=None,ground=False,rotation=None,markers=None):
    """Return the matrix, or None when nothing was asked for, and the report entry."""
    stats=measure(body,meshes)
    record={"measured":stats,"applied":height is not None or bool(ground)}
    if not record["applied"]:return None,record
    m=solve_matrix(stats,height,ground)
    turn=np.eye(4)
    if rotation is not None:turn[:3,:3]=rotation
    # matrix applies after orientation.rotation_matrix; imported_to_output holds both.
    record.update(height=height,ground=bool(ground),scale=float(m[0,0]),matrix=m.tolist(),imported_to_output=(m@turn).tolist(),
                  result=measure(apply(m,body),[apply(m,v) for v in meshes]))
    if markers:record["markers"]={k:apply(m@turn,p).tolist() for k,p in markers.items()}
    return m,record
