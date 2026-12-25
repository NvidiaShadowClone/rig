import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"engine"))
import bpy
from mathutils import Vector
from rig_tools import snap,LIMBS
from controls import reset,move_control
bpy.ops.wm.open_mainfile(filepath=sys.argv[sys.argv.index("--")+1],load_ui=False)
rig=next(o for o in bpy.context.scene.objects if o.type=="ARMATURE")
results=[]
for prop,(up,low,end,target,pole) in LIMBS.items():
 reset(rig);rig[prop]=1.;rig.update_tag();bpy.context.view_layer.update()
 a=rig.data.bones[up].head_local;c=rig.data.bones[low].tail_local
 move_control(rig,target,-.13*(c-a))
 try:
  fk=snap(rig,prop,"FK");ik=snap(rig,prop,"IK");results.append({"limb":prop,"FK":fk,"IK":ik,"passed":True})
 except Exception as e:results.append({"limb":prop,"passed":False,"error":str(e)})
print("SNAP_TEST",json.dumps(results),flush=True)
assert all(r["passed"] for r in results)
