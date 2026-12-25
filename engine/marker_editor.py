"""Native Blender 3D landmark editor, launched as a separate local window."""
import sys,argparse
from textwrap import wrap
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from bpy_extras import view3d_utils
from bpy.props import EnumProperty, StringProperty
from worker import import_model,select_body,orient_and_fit
from markers import LANDMARKS,LABELS,from_bones,save,load,source_digest,problem
from fit import FitError

STATE={}
PREFIX="VLZ • "
def markers():
    return {o["vlz_landmark"]:o for o in bpy.context.scene.objects if o.type=="EMPTY" and "vlz_landmark" in o}
def place(name,point):
    objects=markers()
    if name in objects:o=objects[name]
    else:
        o=bpy.data.objects.new(PREFIX+LABELS[name],None)
        STATE["collection"].objects.link(o);o["vlz_landmark"]=name
        o.empty_display_type="SPHERE";o.empty_display_size=STATE["height"]*.012
        o.show_in_front=True;o.show_name=True
        o.color=(.25,.85,.63,1) if name.endswith(".L") else (.26,.52,.95,1) if name.endswith(".R") else (.97,.75,.28,1)
    o.location=Vector(point)
    return o

def select(name):
    o=markers().get(name)
    if o is None:return False
    bpy.ops.object.select_all(action="DESELECT");o.select_set(True);bpy.context.view_layer.objects.active=o
    return True

def write_file():
    m=STATE["rotation"]
    points={name:np.asarray(o.matrix_world.translation,float) if m is None else m.T@np.asarray(o.matrix_world.translation,float) for name,o in markers().items()}
    if not points:raise FitError("Place at least one landmark before saving")
    if source_digest(STATE["source"])!=STATE["digest"]:raise FitError("The model file changed after this editor opened; close the editor and reopen it")
    path=save(STATE["output"],STATE["source"],points,m)
    STATE["problem"]=problem({n:np.asarray(o.matrix_world.translation,float) for n,o in markers().items()},STATE["vertices"],m)
    return path

def items(self,context):
    present=markers()
    return [(k,LABELS[k]+(" ✓" if k in present else " · missing"),"Joint center",i) for i,k in enumerate(LANDMARKS)]

class VLZ_OT_place(bpy.types.Operator):
    bl_idname="vlz_marker.place"
    bl_label="Place on body"
    bl_description="Click the model to place the chosen marker inside the first surface layer"
    bl_options={"REGISTER","UNDO"}
    def invoke(self,context,event):
        if context.area.type!="VIEW_3D":return {"CANCELLED"}
        self.area=context.area
        self.name=context.scene.vlz_marker_name
        context.window.cursor_modal_set("CROSSHAIR")
        context.window_manager.modal_handler_add(self)
        self.report({"INFO"},"Click the character surface; Esc cancels. Orbit before placing.")
        return {"RUNNING_MODAL"}
    def modal(self,context,event):
        if event.type=="ESC" or event.type=="RIGHTMOUSE":
            context.window.cursor_modal_restore();return {"CANCELLED"}
        if event.type=="LEFTMOUSE" and event.value=="PRESS":
            reg=next((r for r in self.area.regions if r.type=="WINDOW"),None)
            if reg is None:return {"PASS_THROUGH"}
            co=(event.mouse_x-reg.x,event.mouse_y-reg.y)
            if not (0<=co[0]<reg.width and 0<=co[1]<reg.height):return {"PASS_THROUGH"}
            rv3d=self.area.spaces.active.region_3d
            direction=view3d_utils.region_2d_to_vector_3d(reg,rv3d,co).normalized()
            origin=view3d_utils.region_2d_to_origin_3d(reg,rv3d,co,clamp=STATE["height"]*10)
            obj=STATE["body"];inv=obj.matrix_world.inverted()
            lo=inv@origin;ld=(inv.to_3x3()@direction).normalized()
            p,n,i,d=STATE["tree"].ray_cast(lo,ld,STATE["height"]*30)
            if p is None:
                self.report({"WARNING"},"No body surface hit. Click the visible body.");return {"RUNNING_MODAL"}
            q,_,_,_=STATE["tree"].ray_cast(p+ld*STATE["height"]*.00003,ld,STATE["height"]*2.)
            if q is None:
                self.report({"WARNING"},"No second surface found; use another view or select and move a marker.");return {"RUNNING_MODAL"}
            center=obj.matrix_world@((p+q)*.5)
            place(self.name,center);select(self.name)
            context.window.cursor_modal_restore();self.area.tag_redraw()
            self.report({"INFO"},f"{LABELS[self.name]} placed at ray midpoint")
            return {"FINISHED"}
        return {"PASS_THROUGH"}

class VLZ_OT_select(bpy.types.Operator):
    bl_idname="vlz_marker.select";bl_label="Select marker"
    def execute(self,context):
        if not select(context.scene.vlz_marker_name):self.report({"WARNING"},"Marker has not been placed");return {"CANCELLED"}
        return {"FINISHED"}

class VLZ_OT_remove(bpy.types.Operator):
    bl_idname="vlz_marker.remove";bl_label="Remove marker";bl_options={"UNDO"}
    def execute(self,context):
        o=markers().get(context.scene.vlz_marker_name)
        if o:bpy.data.objects.remove(o,do_unlink=True)
        return {"FINISHED"}

class VLZ_OT_next(bpy.types.Operator):
    bl_idname="vlz_marker.next";bl_label="Next landmark"
    def execute(self,context):
        index=LANDMARKS.index(context.scene.vlz_marker_name)
        present=markers()
        remaining=[k for k in LANDMARKS[index+1:]+LANDMARKS[:index+1] if k not in present]
        context.scene.vlz_marker_name=remaining[0] if remaining else LANDMARKS[(index+1)%len(LANDMARKS)]
        select(context.scene.vlz_marker_name)
        return {"FINISHED"}

class VLZ_OT_restore(bpy.types.Operator):
    bl_idname="vlz_marker.restore";bl_label="Restore automatic estimates";bl_options={"UNDO"}
    def execute(self,context):
        if not STATE["suggestions"]:self.report({"WARNING"},"Automatic placement could not establish this body");return {"CANCELLED"}
        for k,q in STATE["suggestions"].items():place(k,q)
        self.report({"INFO"},"Automatic joint estimates restored")
        return {"FINISHED"}

class VLZ_OT_save(bpy.types.Operator):
    bl_idname="vlz_marker.save";bl_label="Save landmarks"
    def execute(self,context):
        try:p=write_file()
        except Exception as e:self.report({"ERROR"},str(e));return {"CANCELLED"}
        context.scene.vlz_marker_status=f"Saved {len(markers())}/{len(LANDMARKS)} joints"
        if STATE["problem"]:
            context.scene.vlz_marker_status+=", but they will be refused"
            self.report({"WARNING"},"Saved, but a run will refuse these markers: "+STATE["problem"]);return {"FINISHED"}
        self.report({"INFO"},"Landmarks saved: "+str(p));return {"FINISHED"}

class VLZ_PT_panel(bpy.types.Panel):
    bl_label="VaultLabz Joint Markers"
    bl_idname="VLZ_PT_joint_markers"
    bl_space_type="VIEW_3D";bl_region_type="UI";bl_category="VaultLabz"
    def draw(self,context):
        layout=self.layout;current=markers();n=len(current)
        layout.label(text=f"{n} / {len(LANDMARKS)} joint centers",icon="ARMATURE_DATA")
        layout.label(text=STATE.get("status","Ready"))
        layout.prop(context.scene,"vlz_marker_name",text="Joint")
        row=layout.row(align=True);row.operator("vlz_marker.place",icon="PIVOT_CURSOR");row.operator("vlz_marker.next",text="",icon="TRIA_RIGHT")
        row=layout.row(align=True);row.operator("vlz_marker.select",icon="RESTRICT_SELECT_OFF");row.operator("vlz_marker.remove",text="",icon="X")
        if context.scene.vlz_marker_name in current:
            o=current[context.scene.vlz_marker_name];layout.prop(o,"location",text="Center")
        layout.label(text="Select a marker and press G to adjust.")
        layout.label(text="Orbit the view to check its depth.")
        layout.operator("vlz_marker.restore",icon="LOOP_BACK")
        layout.separator()
        layout.operator("vlz_marker.save",icon="FILE_TICK")
        layout.label(text=context.scene.vlz_marker_status or "No marker file saved yet")
        if STATE.get("problem"):
            for line in wrap(STATE["problem"],38):layout.label(text=line)
        layout.label(text="Return to AutoRig to run validation.")

class VLZ_PT_error(bpy.types.Panel):
    bl_label="Model could not be opened"
    bl_idname="VLZ_PT_marker_error"
    bl_space_type="VIEW_3D";bl_region_type="UI";bl_category="VaultLabz"
    def draw(self,context):
        for line in wrap(STATE["error"],38):self.layout.label(text=line)

CLASSES=(VLZ_OT_place,VLZ_OT_select,VLZ_OT_remove,VLZ_OT_next,VLZ_OT_restore,VLZ_OT_save,VLZ_PT_panel)

# Dynamic enums must retain string references in Blender's Python API.
ENUM_ITEMS=[]
def safe_items(self,context):
    global ENUM_ITEMS
    ENUM_ITEMS=items(self,context)
    return ENUM_ITEMS

def register():
    for c in CLASSES:bpy.utils.register_class(c)
    bpy.types.Scene.vlz_marker_name=EnumProperty(name="Landmark",items=safe_items)
    bpy.types.Scene.vlz_marker_status=StringProperty(default="")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--input",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--headless-save",action="store_true")
    args=p.parse_args(sys.argv[sys.argv.index("--")+1:])
    source=args.input.resolve();output=args.output.resolve()
    try:
        digest=source_digest(source)
        meshes=import_model(source)
        if meshes is None:raise RuntimeError("This model already has a skeleton. Use Auto mode to preserve an existing skeleton.")
        body,data=select_body(meshes)
    except Exception as ex:
        if args.headless_save:raise
        STATE["error"]=str(ex);print("VLZ_MARKERS_ERROR |",ex,flush=True)
        bpy.utils.register_class(VLZ_PT_error)
        for screen in bpy.data.screens:
            for area in screen.areas:
                if area.type=="VIEW_3D":area.spaces.active.show_region_ui=True
        return
    report={};suggestions={};rotation=None
    try:
        bones,notes,_=orient_and_fit(body,data,report,"auto","body")
        suggestions=from_bones(bones);rotation=np.asarray(report["orientation"]["rotation_matrix"],float)
        status="Automatic estimates available"
    except FitError:
        status="Manual placement needed"
    v,e,t=data[body]
    # The body is expressed in the editor's canonical coordinates after fitting.
    H=float(np.ptp(v,axis=0).max())
    coll=bpy.data.collections.new("VaultLabz Joint Markers");bpy.context.scene.collection.children.link(coll)
    tree=BVHTree.FromPolygons(v.tolist(),t.tolist(),all_triangles=True)
    STATE.update(source=source,digest=digest,vertices=v,output=output,body=body,height=H,collection=coll,rotation=rotation,suggestions=suggestions,tree=tree,status=status)
    for o in meshes:
        if o!=body:o.hide_set(True)
    for k,q in suggestions.items():place(k,q)
    # A previously saved marker document may be reopened when the source hash matches.
    if output.is_file():
        try:
            previous,_=load(output,source)
            for k,q in previous.items():place(k,q if rotation is None else rotation@q)
        except Exception as ex:print("VLZ marker reload skipped:",ex)
    register();bpy.context.scene.vlz_marker_name="pelvis"
    if select("pelvis")==False:
        bpy.context.view_layer.objects.active=body;body.select_set(True)
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type=="VIEW_3D":
                sp=area.spaces.active;sp.show_region_ui=True;sp.shading.type="SOLID";sp.shading.color_type="MATERIAL"
                rv=sp.region_3d;rv.view_location=Vector((v.min(0)+v.max(0))*.5);rv.view_distance=H*1.9
                from mathutils import Quaternion
                rv.view_rotation=Quaternion((1,0,0),1.57079632679);rv.view_perspective="ORTHO"
    print(f"VLZ_MARKERS | {len(markers())} / {len(LANDMARKS)} | {output}",flush=True)
    if args.headless_save:
        write_file();print("VLZ_MARKERS_SAVED",flush=True)
if __name__=="__main__":main()
