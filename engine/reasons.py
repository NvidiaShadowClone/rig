"""Stable codes and one-sentence advice for rejected jobs. Standard library only."""
OPEN_LIMIT=.01
PLACE="place joints in Advanced."
# First match wins. Each term is lower-case text from a message the code really raises.
REASONS=[
    ("already_rigged",("existing skeleton detected",),"This model already has a skeleton. Keep hand detail on auto and remove markers to preserve it."),
    ("arms_not_found",("arm not extended","arm span too small","arm slice missing","unsupported arm pose","arm joint spacing"),
     "The arms were not found. Hold them out in a T or A pose, or "+PLACE),
    ("limbs_not_separated",("leg separation could not","legs appear fused"),"The legs look joined. Leave a gap between them, or "+PLACE),
    ("bones_outside_mesh",("containment","external bone"),"Some bones fell outside the body. Try an upright A or T pose, or "+PLACE),
    ("not_upright",("expected an upright","torso could not","insufficient surface near","missing leg","foot extension","feet point","limb asymmetry"),
     "No upright body was recognised. Use an even T or A pose, or "+PLACE),
    ("floating_parts",("too many vertices far from the body",),"A separate part sits far from the body. Move it closer or delete it, then retry."),
    ("too_dense",("vertex limit",),"Reduce the mesh to fewer than 300,000 vertices."),
    ("unsupported_mesh_data",("modifiers or shape keys",),"Apply the modifiers and remove the shape keys, then export the model again."),
    ("fingers_not_found",("digit",),"Choose Body in Advanced for a single bone per hand."),
    ("unbound_skin",("unbound","no skinned"),"Check that the mesh is bound to a single skeleton."),
    ("animation_changed",("animation changed","duration changed"),"Keep the original clip. Retry with BLEND only."),
    ("deformation_failed",("skinning candidate","deformation validation","overlap audit","control validation"),
     "Separate touching limbs and check joint placement in Advanced."),
    ("blender_failed",("blender exited","permission denied"),"Check Blender and folder permissions. See the job log for details."),
    ("time_limit",("time limit",),"Blender took too long. Try fewer vertices, or --timeout on the command line."),
    ("disk_full",("no space",),"Free up disk space or choose a different output folder."),
]
OPEN=("open_or_hollow_mesh","The surface has holes and bones fell outside it. Close the holes, or "+PLACE)

def explain(message,open_edges=0.):
    """(code, advice) for an error message, or (None, None) when the cause is not known.

    open_edges is the measured fraction of border edges, if it was measured.
    """
    if message.startswith("Check ") and " during " in message:return "deformation_failed",message
    low=message.lower()
    if "marker" in low and "existing skeleton" not in low:return None,None
    for code,terms,advice in REASONS:
        if any(term in low for term in terms):
            if code=="bones_outside_mesh" and open_edges>OPEN_LIMIT:return OPEN
            return code,advice
    return None,None
