"""Round-trip an already skinned model without replacing its bind or action."""
import bpy, numpy as np, shutil, math
from mathutils.kdtree import KDTree
from fit import FitError

def digest(path):
    import hashlib
    h=hashlib.sha256()
    with open(path,'rb') as stream:
        for part in iter(lambda:stream.read(1024*1024),b''):h.update(part)
    return h.hexdigest()

def inspect_scene():
    scene=bpy.context.scene
    arms=[a for a in scene.objects if a.type=='ARMATURE']
    if len(arms)!=1: raise FitError('Select a single character with one skeleton.')
    rig=arms[0]
    meshes=[o for o in scene.objects if o.type=='MESH' and o.find_armature()==rig]
    if not meshes:raise FitError('The skeleton has no skinned mesh.')
    bones={b.name for b in rig.data.bones}
    count=0
    for o in meshes:
        groups={g.index for g in o.vertex_groups if g.name in bones}
        for vertex in o.data.vertices:
            total=sum(g.weight for g in vertex.groups if g.group in groups)
            if not math.isfinite(total) or total<1e-6:raise FitError('Source rig contains unbound vertices in '+o.name)
            count+=1
    action=rig.animation_data and rig.animation_data.action
    start,end=map(round,action.frame_range) if action else (1,1)
    scene.frame_start=start;scene.frame_end=end
    samples=[]
    for frame in sorted(set(np.linspace(start,end,5).round().astype(int))):
        scene.frame_set(int(frame))
        graph=bpy.context.evaluated_depsgraph_get()
        parts=[]
        for o in meshes:
            obj=o.evaluated_get(graph)
            xyz=np.empty(len(obj.data.vertices)*3,np.float32)
            obj.data.vertices.foreach_get('co',xyz)
            mat=np.array(obj.matrix_world)
            parts.append(xyz.reshape(-1,3)@mat[:3,:3].T+mat[:3,3])
        samples.append(np.vstack(parts))
    scene.frame_set(start)
    if not all(np.isfinite(a).all() for a in samples):raise FitError('Nonfinite skin coordinates.')
    return bones,count,(start,end),samples

def other_clips():
    """Skeleton actions besides the active one, which is the only one converted."""
    rig=next(a for a in bpy.context.scene.objects if a.type=='ARMATURE')
    active=rig.animation_data and rig.animation_data.action
    return sorted(a.name for a in bpy.data.actions if a!=active and
                  any(c.data_path.startswith('pose.bones') for c in getattr(a,'fcurves',())))

def preserve(args,report):
    if args.markers or args.hands=='required':
        raise FitError('Existing skeleton detected. Use auto hand detail and remove marker overrides to preserve it.')
    print("AUTORIG | Checking source skeleton and animation",flush=True)
    bones,count,span,ref=inspect_scene()
    fps=bpy.context.scene.render.fps; base=bpy.context.scene.render.fps_base
    size=float(np.ptp(ref[0],axis=0).max())
    if size<1e-7:raise FitError('Empty skin bounds')
    report.update(selected_method='Preserve source skeleton and animation',fit={'bone_count':len(bones)},
                  source_frames=span,export_verification=[])
    converted=[f.upper() for f in args.formats if f!='blend' and args.input.suffix.lower()!='.'+f]
    clips=other_clips() if converted else []
    if clips:report['warnings'].append('The converted '+' and '.join(converted)+' contains only the active animation. Left out: '+', '.join(clips))
    stage=args.output/'.staging';stage.mkdir()
    names=['character.'+f for f in args.formats]
    try:
        for f,name in zip(args.formats,names):
            print("AUTORIG | Processing "+f.upper(),flush=True)
            path=stage/name
            if args.input.suffix.lower()=='.'+f and f!='blend':
                shutil.copyfile(args.input,path)
            elif f=='blend':
                lost=[]
                for img in bpy.data.images:
                    if img.source!="FILE" or img.packed_file:continue
                    try:img.pack()
                    except RuntimeError:lost.append(img.name)
                if lost:report['warnings'].append('Textures not found, so not stored in the BLEND: '+', '.join(lost))
                bpy.ops.wm.save_as_mainfile(filepath=str(path),copy=True)
            elif f=='glb':
                bpy.ops.export_scene.gltf(filepath=str(path),export_format='GLB',export_animations=True,
                    export_all_influences=True,export_frame_range=True,export_animation_mode='SCENE')
            else:
                bpy.ops.export_scene.fbx(filepath=str(path),add_leaf_bones=False,bake_anim=True,
                    bake_anim_use_all_actions=False,bake_anim_use_nla_strips=False,bake_anim_simplify_factor=0,
                    path_mode='COPY',embed_textures=True)
        for f,name in zip(args.formats,names):
            if args.input.suffix.lower()=='.'+f:
                print("AUTORIG | Checking unchanged "+f.upper()+" copy",flush=True)
                if digest(stage/name)!=args.original_hash:
                    raise FitError("Source changed during export or the copy is incomplete")
                report["export_verification"].append(dict(format=f,bones=len(bones),weighted_vertices=count,
                    frames=span,verification="SHA-256 identical to inspected input",sha256=args.original_hash,status="PASS"))
                continue
            print("AUTORIG | Verifying "+f.upper()+" animation",flush=True)
            path=str(stage/name)
            bpy.ops.wm.read_factory_settings(use_empty=True)
            bpy.context.scene.render.fps=fps
            bpy.context.scene.render.fps_base=base
            if f=='blend':bpy.ops.wm.open_mainfile(filepath=path,load_ui=False)
            elif f=='glb':bpy.ops.import_scene.gltf(filepath=path)
            # The importer moves every key by one frame by default.
            else:bpy.ops.import_scene.fbx(filepath=path,use_image_search=False,anim_offset=0.)
            b,n,frames,poses=inspect_scene()
            if not bones.issubset(b) or len(ref)!=len(poses):raise FitError('Skeleton or animation missing from '+f)
            if frames!=span:raise FitError("Animation duration changed during "+f+" conversion")
            peak=0.
            for src,dst in zip(ref,poses):
                if np.array_equal(src,dst):continue
                for a,c in [(src,dst),(dst,src)]:
                    tree=KDTree(len(c))
                    for j,co in enumerate(c):tree.insert(co,j)
                    tree.balance()
                    peak=max(peak,max(tree.find(pt)[2] for pt in a[::max(1,len(a)//2000)])/size)
            report['export_verification'].append(dict(format=f,bones=len(b),weighted_vertices=n,frames=frames,
                max_relative_surface_error=peak,sampled_poses=len(poses),status='PASS' if peak<=.01 else 'REVIEW'))
            del poses,src,dst
            if peak>.01:raise FitError('Animation changed during '+f+' conversion')
        for name in names:(stage/name).replace(args.output/name)
        report.update(status='PASS',exports=names)
    except Exception:
        for name in names:(args.output/name).unlink(missing_ok=True)
        raise
    finally:shutil.rmtree(stage,ignore_errors=True)
