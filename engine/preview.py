"""Preview an exported rig in an untitled Blender scene. Never save over the job."""
import sys,math,bpy
from mathutils import Vector,Quaternion

def start(path,mode):
    bpy.ops.wm.read_homefile(filepath=path,load_ui=False,use_splash=False)
    if bpy.data.filepath:raise RuntimeError("Expected an untitled preview")
    bpy.context.preferences.view.show_splash=False
    scene=bpy.context.scene
    rig=next(o for o in scene.objects if o.type=='ARMATURE')
    if mode not in ('Source','Weights'):
        if not rig.get('vaultlabz_rig_version'):raise RuntimeError('Body controls required')
        zs=[b.head_local.z for b in rig.data.bones if b.use_deform]+[b.tail_local.z for b in rig.data.bones if b.use_deform]
        h=max(zs)-min(zs)
        scene.frame_start=1
        frames={'Walk':32,'Run':20,'Crouch':48,'Jump':40}[mode]
        scene.frame_end=frames
        scene.render.fps=24
        scene.render.fps_base=1
        def move(name,delta,f):
            b=rig.pose.bones['CTRL_'+name]
            b.location=b.bone.matrix_local.to_3x3().inverted()@(Vector(delta)*h)
            b.keyframe_insert(data_path='location',frame=f)
        for f in range(1,frames+2,2):
            t=(f-1)/frames
            a=math.tau*t
            step=math.cos(a)
            swing=math.sin(a)
            crouch=(1-step)*.5 if mode=='Crouch' else 0.
            lift=0.
            if mode=='Jump':
                air=max(0.,1-((t-.5)/.26)**2)
                lift=.14*air
                crouch=max(0.,1-abs(abs(t-.5)-.30)/.16)
            stride=mode in ('Walk','Run')
            run=mode=='Run'
            sink=(.038 if run else .021)+.012*step*step if stride else .115*crouch
            move('hips',(0,.048*crouch,lift-sink),f)
            for side,sign in [('L',1),('R',-1)]:
                dy=sign*step*(.108 if run else .072) if stride else 0.
                dz=max(0,sign*swing)*(.106 if run else .048) if stride else 0.
                move('foot_ik.'+side,(0,dy,lift+dz),f)
                arm_y=-dy-.065*crouch
                move('hand_ik.'+side,(-sign*.035 if not rig.get('relaxed_arms') else sign*.008,
                    arm_y,lift-sink+.03+.035*crouch),f)
        rig.animation_data.action.name='VaultLabz '+mode+' preview'
    scene.frame_set(scene.frame_start)
    bpy.context.view_layer.update()
    meshes=[o for o in scene.objects if o.type=='MESH' and o.find_armature()==rig]
    pts=[o.matrix_world@Vector(pt) for o in meshes for pt in o.bound_box]
    if not pts:return
    lo=Vector(tuple(min(p[i] for p in pts) for i in range(3)))
    hi=Vector(tuple(max(p[i] for p in pts) for i in range(3)))
    inspect=mode=='Weights'
    def paint():
        if bpy.context.mode!='OBJECT':bpy.ops.object.mode_set(mode='OBJECT')
        bpy.ops.object.select_all(action='DESELECT')
        body=max(meshes,key=lambda m:len(m.data.vertices))
        body.select_set(True)
        bpy.context.view_layer.objects.active=body
        group=body.vertex_groups.get('upper_arm.L')
        if group is not None:body.vertex_groups.active_index=group.index
        rig.hide_set(True)
        bpy.ops.object.mode_set(mode='WEIGHT_PAINT')
        print("Inspecting",body.name,bpy.context.mode,body.vertex_groups.active.name,flush=True)
    if bpy.app.background:
        if inspect:paint()
        return
    def show():
        wm=bpy.context.window_manager
        if not wm or not wm.windows:return .2
        win=wm.windows[0]
        with bpy.context.temp_override(window=win):
            if inspect:paint()
            for area in bpy.context.screen.areas:
                if inspect and area.type=='PROPERTIES':area.spaces.active.context='DATA'
                if area.type=='VIEW_3D':
                    space=area.spaces.active
                    space.overlay.show_overlays=inspect
                    space.overlay.show_floor=False
                    space.shading.color_type='MATERIAL'
                    rv=space.region_3d
                    rv.view_location=(lo+hi)*.5
                    rv.view_rotation=Quaternion((0,0,1),.38)@Quaternion((1,0,0),1.49)
                    rv.view_perspective='ORTHO'
                    rv.view_distance=max(hi-lo)*2.1
            if not inspect and not bpy.context.screen.is_animation_playing:bpy.ops.screen.animation_play()
        
        print("Preview playback",win.screen.is_animation_playing,flush=True)
        return None
    bpy.app.timers.register(show,first_interval=.25)

if __name__=='__main__':start(*sys.argv[sys.argv.index('--')+1:])
