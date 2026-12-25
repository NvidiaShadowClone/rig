"""Rig a body with loose trouser legs in real Blender and check whose weights they get.

blender --background --python-exit-code 1 --python tests/blender_clothing_weights.py
"""
import sys,tempfile
from pathlib import Path
import bpy
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from autorig import run_job

def check(name,ok,detail=""):
    print(("PASS " if ok else "FAIL ")+name+" "+str(detail),flush=True)
    if not ok:raise AssertionError(name+" "+str(detail))

def add(name,verts,faces):
    mesh=bpy.data.meshes.new(name);mesh.from_pydata(verts,[],faces);mesh.update()
    bpy.context.collection.objects.link(bpy.data.objects.new(name,mesh))

def leg(body,sign,extra=False):
    """Trouser leg 0.03 outside the body: its inner side is closer to the other leg."""
    M=body.matrix_world;R=M.to_3x3().inverted().transposed()
    p=[M@v.co for v in body.data.vertices];n=[(R@v.normal).normalized() for v in body.data.vertices]
    faces=[list(f.vertices) for f in body.data.polygons if all(.12<p[i].z<.38 and sign*p[i].x>0 for i in f.vertices)]
    ids=sorted({i for f in faces for i in f});at={i:k for k,i in enumerate(ids)}
    verts=[p[i]+n[i]*.03 for i in ids];faces=[[at[i] for i in f] for f in faces]
    check("inner side crosses the middle",min(sign*v.x for v in verts)<0)
    if extra:   # a disc too far away for a trusted match
        k=len(verts)
        verts+=[(sign*.087+x,-.17,.25+z) for x,z in ((-.01,-.01),(.01,-.01),(.01,.01),(-.01,.01))]
        faces.append([k,k+1,k+2,k+3])
    return verts,faces

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(ROOT/"examples/mannequin_T.glb"))
body=next(o for o in bpy.context.scene.objects if o.type=="MESH")
for name,sign,extra in (("LegA",1,True),("LegB",-1,False)):add(name,*leg(body,sign,extra))
with tempfile.TemporaryDirectory() as folder:
    source=Path(folder)/"dressed.glb"
    bpy.ops.export_scene.gltf(filepath=str(source),export_format="GLB")
    dest,report=run_job(bpy.app.binary_path,source,Path(folder)/"out",["glb"],hands="body",rig="deform")
    check("job passes",report.get("status")=="PASS",report.get("error",""))
    layers=report["layers"]
    check("both layers reported",set(layers)=={"LegA","LegB"},layers)
    for name,c in layers.items():
        check(name+" counts add up",c["confident"]+c["filled"]+c["fallback"]==c["vertices"])
        check(name+" has trusted and filled vertices",c["confident"]>0 and c["filled"]>0)
    check("only the disc uses the fallback",(layers["LegA"]["fallback"],layers["LegB"]["fallback"])==(4,0))
    check("fallback warning",any("LegA" in x for x in report["warnings"]))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(dest/"character.glb"))
    seen=[]
    for o in bpy.context.scene.objects:
        if o.type!="MESH" or not o.name.startswith("Leg"):continue
        side={g.index:g.name[-2:] for g in o.vertex_groups if g.name.startswith(("thigh.","shin.","foot.","toe"))}
        most={".L":0.,".R":0.}
        for v in o.data.vertices:
            total={".L":0.,".R":0.}
            for g in v.groups:
                if g.group in side:total[side[g.group]]+=g.weight
            for s in most:most[s]=max(most[s],total[s])
        own=max(most,key=most.get);other=".R" if own==".L" else ".L"
        check(o.name+" follows one leg only",most[own]>.9 and most[other]<.001,most)
        seen.append(own)
    check("each trouser leg follows its own side",sorted(seen)==[".L",".R"],seen)
print("CLOTHING_TEST PASS",flush=True)
