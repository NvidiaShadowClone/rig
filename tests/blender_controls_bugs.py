"""Bends, IK limits, preserved rigs and the marker editor in real Blender.

blender --background --python-exit-code 1 --python tests/blender_controls_bugs.py
"""
import math,sys,tempfile
from pathlib import Path
from types import SimpleNamespace as N
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"engine"))
import bpy
import numpy as np
import controls,game,marker_editor,preserve,rig_tools,worker
from markers import from_bones
from weights import geometry_weights

def character(name,change=None,hands="auto"):
    meshes=worker.import_model(ROOT/f"examples/mannequin_{name}.glb")
    body,data=worker.select_body(meshes)
    bones,notes,_=worker.orient_and_fit(body,data,{},"auto",hands)
    if change:
        points=from_bones(bones);change(points)
        bones,notes,_=worker.orient_and_fit(body,data,{},"auto","body",points,np.eye(3))
    rig=worker.create_rig(bones)
    if notes["unchecked_bends"]:rig["unchecked_bends"]=",".join(notes["unchecked_bends"])
    return rig,body,data,bones,notes

def controlled(*a,**kw):
    rig,body,data,bones,notes=character(*a,**kw)
    H=notes["height"];front=1 if notes["front_axis"]=="+Y" else -1
    controls.align_chain_rolls(rig,H,front)
    calibration=controls.build_controls(rig,H,front,[body])
    result=controls.validate_controls(rig,[(body,data[body])],H,front)
    return rig,H,front,calibration,result

def facing_after(rig,side,front):
    angle=math.radians(-40);shin=rig.pose.bones["shin."+side]
    shin.rotation_quaternion=(math.cos(angle/2),0,0,math.sin(angle/2));controls.update(rig)
    thigh=rig.pose.bones["thigh."+side];line=(shin.tail-thigh.head).normalized()
    return controls.facing(controls.perpendicular(thigh.tail-thigh.head,line),front,"leg")

def check_bends():
    for name in ("T","A","fingers"):
        rig,H,front,calibration,result=controlled(name,hands="required" if name=="fingers" else "auto")
        assert result["passed"],(name,[r for r in result["tests"] if not r["passed"]])
        assert not result["wrong_bends"],(name,result["wrong_bends"])
        print("BENDS",name,{k:round(c["pole_alignment"],3) for k,c in calibration.items()},flush=True)
        # A natural knee bend made in FK must be reachable by IK.
        for side in ("L","R"):
            controls.reset(rig);controls.set_switch(rig,"IK_leg_"+side,0.)
            # The local Z axis is the hinge; flexion is a negative turn about it.
            assert facing_after(rig,side,front)>0
            assert rig_tools.snap(rig,"IK_leg_"+side,"IK")["passed"]

def check_straight():
    def straighten(p):
        for s in "LR":
            p["knee."+s]=(p["hip."+s]+p["ankle."+s])/2;p["elbow."+s]=(p["shoulder."+s]+p["wrist."+s])/2
    calibration=controlled("T",straighten)[3]
    print("STRAIGHT",{k:round(c["pole_alignment"],3) for k,c in calibration.items()},flush=True)
    assert all(c["pole_alignment"]>.5 for c in calibration.values()),calibration

def skinned(folder,image=None,clips=()):
    rig,body,data,bones,notes=character("T")
    v,e,t=data[body];worker.bind(body,rig,bones,geometry_weights(v,bones,e)[0])
    if image:
        mat=bpy.data.materials.new("skin");mat.use_nodes=True;tree=mat.node_tree
        node=tree.nodes.new("ShaderNodeTexImage");node.image=image()
        tree.links.new(node.outputs["Color"],next(n for n in tree.nodes if n.type=="BSDF_PRINCIPLED").inputs["Base Color"])
        body.data.materials.clear();body.data.materials.append(mat)
    bone=rig.pose.bones["forearm.L"];bone.rotation_mode="QUATERNION"
    bpy.context.scene.frame_start=0;bpy.context.scene.frame_end=24
    for clip in clips:
        rig.animation_data_create();rig.animation_data.action=bpy.data.actions.new(clip)
        for frame,angle in ((0,0.),(24,.6)):
            bone.rotation_quaternion=(math.cos(angle/2),0,0,math.sin(angle/2));bone.keyframe_insert("rotation_quaternion",frame=frame)
        if clip!=clips[-1]:
            track=rig.animation_data.nla_tracks.new();track.name=clip
            track.strips.new(clip,0,rig.animation_data.action);track.mute=True
    return rig,body,notes

def convert(source,out,*formats):
    out.mkdir()
    worker.import_model(source)
    report={"warnings":[]}
    preserve.preserve(N(markers=None,hands="auto",formats=list(formats),output=out,input=source,original_hash=preserve.digest(source)),report)
    print("PRESERVE",source.name,formats,report["source_frames"],report["warnings"],flush=True)
    return report

def picture():
    img=bpy.data.images.new("skin",8,8);img.pack();return img

def check_preserve(d):
    for name,clips in (("static",()),("walk",("walk",)),("clips",("walk","run"))):
        skinned(d,picture,clips)
        source=d/(name+".glb")
        bpy.ops.export_scene.gltf(filepath=str(source),export_format="GLB")
        report=convert(source,d/(name+"_out"),"fbx")
        assert report["status"]=="PASS"
        assert any("Left out" in w for w in report["warnings"])==(name=="clips"),report["warnings"]
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.fbx(filepath=str(d/(name+"_out")/"character.fbx"),use_image_search=False)
        assert any(i.packed_file for i in bpy.data.images),"FBX has no embedded texture"
    def external():
        img=picture();img.filepath_raw=str(d/"skin.png");img.file_format="PNG";img.save()
        return bpy.data.images.load(str(d/"skin.png"))
    skinned(d,external,("walk",))
    bpy.ops.export_scene.fbx(filepath=str(d/"outside.fbx"),add_leaf_bones=False,path_mode="ABSOLUTE")
    convert(d/"outside.fbx",d/"outside_out","blend")
    bpy.ops.wm.open_mainfile(filepath=str(d/"outside_out"/"character.blend"),load_ui=False)
    assert any(i.packed_file for i in bpy.data.images),"BLEND has no packed texture"

def check_presets(d):
    rig,body,notes=skinned(d)
    worker.export_files(rig,[body],d,["glb"])
    heights=[];real=game.verify_exports
    game.verify_exports=lambda stage,f,bones,snap,height:(heights.append(height),real(stage,f,bones,snap,height))
    game.convert(d/"character.glb","Unity",d/"unity.fbx")
    assert abs(heights[0]-notes["height"])<.01*notes["height"],(heights,notes["height"])

def check_editor(d):
    sys.argv=["blender","--","--input",str(d/"character.glb"),"--output",str(d/"m.json")]
    marker_editor.main()
    assert "skeleton" in marker_editor.STATE["error"] and hasattr(bpy.types,"VLZ_PT_marker_error")

failed=[]
with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
    d=Path(folder)
    for check in (check_bends,check_straight,lambda:check_preserve(d),lambda:check_presets(d),lambda:check_editor(d)):
        try:check()
        except Exception:
            import traceback
            traceback.print_exc();failed.append(check)
if failed:raise SystemExit(f"{len(failed)} CONTROLS_BUGS checks failed")
print("CONTROLS_BUGS PASS",flush=True)
