"""Optional deform rig conversion for newly fitted characters, using the verified GLB."""
import sys,tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bpy,numpy as np
from fit import Bone
from naming import names as engine_names, free_bone_names
from worker import export_files,vertex_snapshot,verify_exports

def convert(source,target,dest):
    fmt='glb' if target=='Godot' else 'fbx'
    dest=Path(dest)
    if dest.suffix.lower()!='.'+fmt or dest.resolve()==Path(source).resolve():raise ValueError('Choose a new export path')
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(source))
    objects=bpy.context.scene.objects
    rig,=[o for o in objects if o.type=='ARMATURE']
    meshes=[o for o in objects if o.type=='MESH']
    if rig.animation_data or len(rig.data.bones) not in (21,51):raise ValueError('Select a newly generated rig')
    table=engine_names(target.lower())
    names={b.name:table[b.name] for b in rig.data.bones}
    if len(set(names.values()))!=len(names):raise ValueError('Ambiguous bone mapping')
    for old,new in names.items():
        rig.data.bones[old].name=new
        for o in meshes:
            if old in o.vertex_groups:o.vertex_groups[old].name=new
    free_bone_names(rig,meshes)
    bpy.context.view_layer.update()
    bones=[Bone(b.name,np.array(rig.matrix_world@b.head_local),np.array(rig.matrix_world@b.tail_local),
                b.parent.name if b.parent else None,'') for b in rig.data.bones]
    snap=vertex_snapshot(meshes,bones)
    with tempfile.TemporaryDirectory(dir=dest.parent) as td:
        stage=Path(td)
        export_files(rig,meshes,stage,[fmt])
        verify_exports(stage,[fmt],bones,snap,float(np.ptp(snap[0][:,2])))
        (stage/('character.'+fmt)).replace(dest)
    print('VERIFIED',target,len(bones),flush=True)

if __name__=='__main__':convert(*sys.argv[sys.argv.index('--')+1:])
