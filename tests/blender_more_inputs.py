"""Write a small file of each added type and import it with the real worker code.
blender --background --python-exit-code 1 --python tests/blender_more_inputs.py"""
import hashlib, json, math, shutil, struct, subprocess, sys, tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"engine"),str(ROOT)]
import bpy, numpy as np
from mathutils import Matrix
import autorig
from fit import FitError
from worker import import_model

SIZE=np.array((.6,.4,1.8))
FACES=[(0,1,3,2),(4,6,7,5),(0,4,5,1),(2,3,7,6),(0,2,6,4),(1,5,7,3)]
def check(ok,text):
    if not ok:raise AssertionError(text)
    print("PASS | "+text,flush=True)
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def reset():bpy.ops.wm.read_factory_settings(use_empty=True)
def box(name="body"):
    mesh=bpy.data.meshes.new(name)
    mesh.from_pydata([((x-.5)*SIZE[0],(y-.5)*SIZE[1],z*SIZE[2]) for x in (0,1) for y in (0,1) for z in (0,1)],[],FACES)
    mesh.update()
    o=bpy.data.objects.new(name,mesh);bpy.context.scene.collection.objects.link(o)
    return o
def rigged():
    o=box();data=bpy.data.armatures.new("rig");rig=bpy.data.objects.new("rig",data)
    bpy.context.scene.collection.objects.link(rig);bpy.context.view_layer.objects.active=rig
    bpy.ops.object.mode_set(mode="EDIT")
    a=data.edit_bones.new("hips");a.head=(0,0,0);a.tail=(0,0,.9)
    b=data.edit_bones.new("spine");b.head=(0,0,.9);b.tail=(0,0,1.8);b.parent=a
    bpy.ops.object.mode_set(mode="OBJECT")
    for name,top in (("hips",False),("spine",True)):
        o.vertex_groups.new(name=name).add([v.index for v in o.data.vertices if (v.co.z>.9)==top],1.,"REPLACE")
    o.parent=rig;o.modifiers.new("skin","ARMATURE").object=rig
def points(o):return np.array([o.matrix_world@v.co for v in o.data.vertices])
def volume(o):
    o.data.calc_loop_triangles();p=points(o)
    return sum(np.dot(p[a],np.cross(p[b],p[c])) for a,b,c in (t.vertices for t in o.data.loop_triangles))/6
def read(path,count=1):
    before=digest(path);meshes=import_model(path)
    check(digest(path)==before,path.name+" is unchanged on disk")
    if meshes is not None:
        check(len(meshes)==count and len(bpy.data.objects)==count,f"{path.name} gives {count} mesh object(s) and nothing else")
        for o in meshes:check(np.allclose(np.array(o.matrix_world),np.eye(4)),path.name+" transform is baked")
    return meshes
def sized(path):
    o,=read(path);size=np.ptp(points(o),axis=0)
    check(np.allclose(size,SIZE,atol=1e-3),f"{path.name} size {size.round(3).tolist()} is right way up in metres")
def rejects(path,text):
    before=digest(path)
    try:import_model(path)
    except FitError as exc:check(text in str(exc),f"{path.name} rejected: {exc}")
    else:raise AssertionError(path.name+" should be rejected")
    check(digest(path)==before,path.name+" is unchanged on disk")
def save(path):bpy.ops.wm.save_as_mainfile(filepath=str(path),copy=True,relative_remap=False)
def vrm(path,**extra):
    """Export the scene as GLB, then add VRM data to its JSON chunk."""
    plain=path.with_suffix(".glb");bpy.ops.export_scene.gltf(filepath=str(plain),export_format="GLB")
    raw=plain.read_bytes();n,=struct.unpack("<I",raw[12:16]);doc=json.loads(raw[20:20+n]);rest=raw[20+n:]
    doc.update(extensions={"VRMC_vrm":{"specVersion":"1.0"}},extensionsUsed=["VRMC_vrm"],**extra)
    body=json.dumps(doc).encode();body+=b" "*(-len(body)%4)
    path.write_bytes(struct.pack("<4sII",b"glTF",2,20+len(body)+len(rest))+struct.pack("<I4s",len(body),b"JSON")+body+rest)
def seconds(path):
    """Length of the first clip in a GLB, read from its JSON chunk."""
    raw=path.read_bytes();n,=struct.unpack("<I",raw[12:16]);doc=json.loads(raw[20:20+n])
    times=[doc["accessors"][s["input"]] for s in doc["animations"][0]["samplers"]]
    return max(t["max"][0] for t in times)-min(t["min"][0] for t in times)
def job(path,out,formats):
    r=subprocess.run(autorig.command(bpy.app.binary_path,path,out,formats),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors="replace",timeout=100)
    report=json.loads((out/"report.json").read_text(encoding="utf-8"))
    if report["status"]!="PASS":print(r.stdout[-4000:],flush=True)
    return report

def run(d):
    # PLY
    reset();box();bpy.ops.wm.ply_export(filepath=str(d/"box.ply"));sized(d/"box.ply")
    (d/"points.ply").write_text("ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\nend_header\n0 0 0\n")
    rejects(d/"points.ply","points only")
    # USD
    for ext in ("usd","usda","usdc","usdz"):
        reset();box();p=d/("box."+ext);bpy.ops.wm.usd_export(filepath=str(p));sized(p)
    corners=[(x*60-30,z*180,20-y*40) for x in (0,1) for y in (0,1) for z in (0,1)]
    (d/"centimetres.usda").write_text('#usda 1.0\n(\n    defaultPrim = "Root"\n    metersPerUnit = 0.01\n    upAxis = "Y"\n)\n'
        'def Xform "Root"\n{\n    def Mesh "body"\n    {\n        int[] faceVertexCounts = '+str([4]*6)+
        '\n        int[] faceVertexIndices = '+str([i for f in FACES for i in f])+
        '\n        point3f[] points = '+str(corners)+'\n    }\n}\n')
    sized(d/"centimetres.usda")
    (d/"broken.usda").write_text("not usd");rejects(d/"broken.usda","")
    reset();rigged();bpy.ops.wm.usd_export(filepath=str(d/"rigged.usdc"))
    check(read(d/"rigged.usdc") is None,"a rigged USD goes to the preserve route")
    for rate in (30,60):
        reset();rigged();scene=bpy.context.scene;scene.render.fps=rate;scene.frame_start=1;scene.frame_end=rate+1
        bone=bpy.data.objects["rig"].pose.bones["spine"];bone.rotation_mode="XYZ"
        for frame,angle in ((1,0),(rate+1,.5)):
            bone.rotation_euler.x=angle;bone.keyframe_insert("rotation_euler",frame=frame)
        p=d/f"moving{rate}.usdc";bpy.ops.wm.usd_export(filepath=str(p),export_animation=True)
        report=job(p,d/f"usd_job{rate}",["glb","fbx"])
        check(report["status"]=="PASS","the worker preserves an animated USD at %d time codes per second"%rate)
        length=seconds(d/f"usd_job{rate}"/"character.glb")
        check(abs(length-1)<.02,f"a one second clip lasts {length:.3f} s")
    # VRM
    reset();box();vrm(d/"box.vrm");sized(d/"box.vrm")
    reset();box();vrm(d/"needs.vrm",extensionsRequired=["TEST_unknown"]);rejects(d/"needs.vrm","could not read this VRM file")
    (d/"broken.vrm").write_bytes(b"glTF");rejects(d/"broken.vrm","not a valid VRM")
    reset();rigged();vrm(d/"rigged.vrm")
    check(import_model(d/"rigged.glb") is None and read(d/"rigged.vrm") is None,"a rigged VRM takes the same route as a rigged GLB")
    report=job(d/"rigged.vrm",d/"vrm_job",["glb"])
    check(report["status"]=="PASS" and report["selected_method"].startswith("Preserve"),"the worker preserves a rigged VRM")
    check(any("VRM" in w for w in report["warnings"]),"the report says what VRM data is dropped")
    # BLEND: hidden, excluded and other-scene meshes, parents, mirroring and scripts
    reset();o=box();parent=bpy.data.objects.new("parent",None);bpy.context.scene.collection.objects.link(parent)
    parent.scale=(1,1,2);parent.location=(5,0,0);o.parent=parent;o.rotation_euler=(0,math.radians(30),0);o.delta_location=(0,1,0)
    twin=bpy.data.objects.new("mirror",o.data);twin.scale=(-1,1,1);twin.location=(-3,0,0);bpy.context.scene.collection.objects.link(twin)
    hidden=box("hidden");hidden.hide_set(True);box("disabled").hide_viewport=True
    coll=bpy.data.collections.new("off");bpy.context.scene.collection.children.link(coll);extra=box("excluded")
    bpy.context.scene.collection.objects.unlink(extra);coll.objects.link(extra);bpy.context.view_layer.layer_collection.children["off"].exclude=True
    other=bpy.data.scenes.new("other");other.collection.objects.link(bpy.data.objects.new("elsewhere",o.data))
    mark=d/"script_ran";t=bpy.data.texts.new("startup.py");t.write(f"open({str(mark)!r},'w').close()\n");t.use_module=True
    pic=bpy.data.images.new("skin",4,4);pic.filepath_raw=str(d/"skin.png");pic.file_format="PNG";pic.save()
    pic.source="FILE";pic.filepath="//skin.png"
    mat=bpy.data.materials.new("skin");mat.use_nodes=True;node=mat.node_tree.nodes.new("ShaderNodeTexImage");node.image=pic;o.data.materials.append(mat)
    bpy.context.view_layer.update();want={x.name:points(x) for x in (o,twin)}
    save(d/"scene.blend")
    meshes=read(d/"scene.blend",2)
    check({x.name for x in meshes}==set(want),"only the visible meshes of the active scene are used")
    for x in meshes:
        check(np.allclose(points(x),want[x.name],atol=1e-5),x.name+" keeps its place, including shear from its parent")
    check(volume(meshes[0])*volume(meshes[1])>0,"a mirrored mesh keeps its faces pointing the same way")
    check(not mark.exists() and not bpy.data.texts and len(bpy.data.scenes)==1,"scripts did not run and were not carried over")
    check(Path(bpy.path.abspath(bpy.data.images["skin"].filepath)).is_file(),"a relative texture path still resolves")
    reset();o=box();o.data.transform(Matrix.Scale(100,4));bpy.context.scene.unit_settings.scale_length=.01
    save(d/"centimetres.blend");sized(d/"centimetres.blend")
    reset();box();bpy.context.scene.collection.objects.link(bpy.data.objects.new("hair",bpy.data.curves.new("hair","CURVE")))
    save(d/"curve.blend");warnings=[];import_model(d/"curve.blend",warnings)
    check(len(warnings)==1 and "hair" in warnings[0],"a visible curve is named in a warning")
    reset();part=box();coll=bpy.data.collections.new("parts");bpy.context.scene.collection.objects.unlink(part);coll.objects.link(part)
    place=bpy.data.objects.new("place",None);place.instance_type="COLLECTION";place.instance_collection=coll
    bpy.context.scene.collection.objects.link(place);save(d/"instances.blend");rejects(d/"instances.blend","make instances real")
    reset();rigged();save(d/"rigged.blend");rejects(d/"rigged.blend","has a skeleton")
    reset();box().modifiers.new("bevel","BEVEL");save(d/"modifier.blend");rejects(d/"modifier.blend","modifiers or shape keys")
    reset();box().shape_key_add(name="Basis");save(d/"shapes.blend");rejects(d/"shapes.blend","modifiers or shape keys")
    reset();box().hide_set(True);save(d/"empty.blend");rejects(d/"empty.blend","no visible mesh")
    (d/"broken.blend").write_bytes(b"not a blend");rejects(d/"broken.blend","could not read this BLEND file")
    (d/"model.dae").write_text("x");rejects(d/"model.dae","Supported inputs")
    # Whole pipeline from a BLEND source
    import_model(ROOT/"examples"/"mannequin_T.glb");save(d/"mannequin.blend");before=digest(d/"mannequin.blend")
    report=job(d/"mannequin.blend",d/"blend_job",["blend","glb"])
    check(report["status"]=="PASS" and len(report["skeleton"])==21,"the worker rigs a mannequin from a BLEND file")
    check(digest(d/"mannequin.blend")==before,"the BLEND source is unchanged after the job")

folder=Path(tempfile.mkdtemp())
try:run(folder)
finally:reset();shutil.rmtree(folder,ignore_errors=True)
print("ALL PASS",flush=True)
