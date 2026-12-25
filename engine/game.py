"""Optional deform rig conversion for newly fitted characters, using the verified GLB."""
import sys,tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bpy,numpy as np
from fit import Bone
from worker import export_files,vertex_snapshot,verify_exports

def mapped(n,target):
    core={'pelvis':'Hips','spine':'Spine','chest':'Chest','neck':'Neck','head':'Head'}
    limb={'thigh':'UpperLeg','shin':'LowerLeg','foot':'Foot','toe':'Toes','clavicle':'Shoulder',
          'upper_arm':'UpperArm','forearm':'LowerArm','hand':'Hand'}
    if target=='Unreal':
        core.update(pelvis='pelvis',spine='spine_01',chest='spine_02',neck='neck_01',head='head')
        if n in core:return core[n]
        body,side=n.rsplit('.',1)
        body={'upper_arm':'upperarm','forearm':'lowerarm','shin':'calf','toe':'ball'}.get(body,body)
        return body.replace('.','_')+'_'+side.lower()
    if target=='Mixamo':
        core['chest']='Spine1'
        limb.update(thigh='UpLeg',shin='Leg',toe='ToeBase',upper_arm='Arm',forearm='ForeArm')
    if n in core:name=core[n]
    else:
        part,side=n.rsplit('.',1)
        prefix={'L':'Left','R':'Right'}[side]
        if '.' in part:
            digit,index=part.split('.')
            if target=='Mixamo':name=prefix+'Hand'+digit.title()+str(int(index))
            else:
                joint=(['Metacarpal','Proximal','Distal'] if digit=='thumb' and target=='Godot' else ['Proximal','Intermediate','Distal'])[int(index)-1]
                name=prefix+('Little' if digit=='pinky' else digit.title())+joint
        else:name=prefix+limb[part]
    return ('mixamorig:' if target=='Mixamo' else '')+name

def convert(source,target,dest):
    fmt='glb' if target=='Godot' else 'fbx'
    dest=Path(dest)
    if dest.suffix.lower()!='.'+fmt or dest.resolve()==Path(source).resolve():raise ValueError('Choose a new export path')
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(source))
    objects=bpy.context.scene.objects
    rig,=[o for o in objects if o.type=='ARMATURE']
    # The glTF importer adds its own mesh as the bone display shape.
    shapes={p.custom_shape for p in rig.pose.bones if p.custom_shape}
    meshes=[o for o in objects if o.type=='MESH' and o not in shapes]
    if not meshes:raise ValueError('The rig has no character mesh')
    if rig.animation_data or len(rig.data.bones) not in (21,51):raise ValueError('Select a newly generated rig')
    names={b.name:mapped(b.name,target) for b in rig.data.bones}
    if len(set(names.values()))!=len(names):raise ValueError('Ambiguous bone mapping')
    for old,new in names.items():
        rig.data.bones[old].name=new
        for o in meshes:
            if old in o.vertex_groups:o.vertex_groups[old].name=new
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
