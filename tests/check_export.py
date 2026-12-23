"""Verify exported armature and weights by reopening each format in Blender."""
import bpy,sys,json,math
from pathlib import Path
paths=[Path(x) for x in sys.argv[sys.argv.index("--")+1:]]
results=[]
for p in paths:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if p.suffix==".blend":bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False)
    elif p.suffix==".fbx":bpy.ops.import_scene.fbx(filepath=str(p),use_anim=False)
    elif p.suffix==".glb":bpy.ops.import_scene.gltf(filepath=str(p))
    else:raise AssertionError(p)
    arms=[o for o in bpy.context.scene.objects if o.type=="ARMATURE"]
    assert len(arms)==1,(p,len(arms))
    arm=arms[0]
    assert len(arm.data.bones) in (21,51),(p,len(arm.data.bones))
    if len(arm.data.bones)==51:
        for side in ("L","R"):
            for digit in ("thumb","index","middle","ring","pinky"):
                assert arm.data.bones[f"{digit}.01.{side}"].parent.name==f"hand.{side}"
                assert arm.data.bones[f"{digit}.03.{side}"].parent.name==f"{digit}.02.{side}"
    assert "pelvis" in arm.data.bones and "forearm.L" in arm.data.bones
    assert arm.data.bones["forearm.L"].parent.name=="upper_arm.L"
    shapes={b.custom_shape for b in arm.pose.bones if b.custom_shape}
    count=0
    for o in bpy.context.scene.objects:
        if o.type!="MESH" or o in shapes:continue
        mods=[m for m in o.modifiers if m.type=="ARMATURE" and m.object==arm]
        assert mods,(p,o.name)
        bonegroups={g.index for g in o.vertex_groups if g.name in arm.data.bones}
        for v in o.data.vertices:
            weights=[g.weight for g in v.groups if g.group in bonegroups and g.weight>0]
            assert 1<=len(weights)<=4,(p,v.index,len(weights))
            assert abs(sum(weights)-1)<1e-3,(p,v.index,sum(weights))
            assert all(math.isfinite(w) for w in weights)
            count+=1
    assert count>100
    results.append({"file":p.name,"bones":len(arm.data.bones),"weighted_vertices":count,"status":"PASS"})
print("REIMPORT_RESULT "+json.dumps(results),flush=True)
