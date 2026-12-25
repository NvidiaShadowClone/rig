"""Move debris found by prepare.debris into its own objects. Runs inside Blender."""
import bpy, bmesh
import numpy as np
from prepare import debris

FLAG="autorig_floating_parts"

def set_aside(meshes,read):
    """Meshes without debris, {debris object: geometry} and a summary (None if there was no debris)."""
    data=[read(o) for o in meshes]
    start=np.cumsum([0]+[len(d[0]) for d in data])
    found=debris(*(np.concatenate([d[k]+(s if k else 0) for d,s in zip(data,start)]) for k in range(3)))
    if found is None:return meshes,{},None
    kept=[];specks={}
    for o,first,last in zip(meshes,start,start[1:]):
        mask=found.mask[first:last]
        if not mask.any():
            kept.append(o);continue
        part=o
        if not mask.all():
            part=o.copy();part.data=o.data.copy();part.name=o.name+" floating parts"
            bpy.context.collection.objects.link(part)
            _keep(part,mask);_keep(o,~mask)
            kept.append(o)
        part[FLAG]=1
        specks[part]=read(part)
    summary={"ignored":found.count,"vertices":int(found.mask.sum()),"area_fraction":found.area_fraction,
             "objects":[o.name for o in specks]}
    return kept,specks,summary

def _keep(o,mask):
    # Whole parts are removed, so the remaining faces, UVs and normals are untouched.
    bm=bmesh.new();bm.from_mesh(o.data)
    bmesh.ops.delete(bm,geom=[v for v,k in zip(bm.verts,mask) if not k],context="VERTS")
    bm.to_mesh(o.data);bm.free();o.data.update()
