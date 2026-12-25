"""Differences between Blender releases, detected by feature rather than by version.

The launcher imports the version policy from here with ordinary Python, so bpy and
NumPy are only imported inside the functions that need them.
"""
TESTED_BLENDER=(4,3)
# Newest release whose notes and API reference were compared with the calls made here.
REVIEWED_BLENDER=(5,3)

def version_note(version,name=None):
    """What is known about this release, or None for the tested one."""
    release=tuple(version[:2]);name=name or ".".join(map(str,version))
    if release==TESTED_BLENDER:return None
    tested="Tested with Blender %d.%d only; this job used %s"%(*TESTED_BLENDER,name)
    if release<TESTED_BLENDER:return tested+", which is older and has not been reviewed."
    if release<=REVIEWED_BLENDER:return tested+", which was checked against Blender's documentation only."
    return tested+", which is newer than any release reviewed for AutoRig."

def has_operator(operator):
    """bpy.ops returns a proxy for any name, so hasattr cannot answer this."""
    try:operator.get_rna_type()
    except (KeyError,AttributeError,RuntimeError):return False
    return True

def import_fbx(path,reset=None):
    """Import with the add-on used since 4.3. Return "legacy" or "native".

    Blender 4.5 added a second importer that also reads ASCII and older files. It
    is a fallback only: bone axes may differ, so a verification must not switch.
    Pass reset, which clears a partly imported scene, to allow the fallback.
    """
    import bpy
    legacy,native=bpy.ops.import_scene.fbx,bpy.ops.wm.fbx_import
    if has_operator(legacy):
        try:
            legacy(filepath=str(path),use_anim=True,use_image_search=False)
            return "legacy"
        except RuntimeError:
            if reset is None or not has_operator(native):raise
        print("AUTORIG | Trying Blender's newer FBX importer",flush=True)
        reset()
    native(filepath=str(path),use_anim=True)
    return "native"

def to_array(value):
    """Float64 copy of a mathutils value; Blender 5.0 exposes them as float32 buffers."""
    import numpy as np
    return np.array(value,dtype=np.float64)
