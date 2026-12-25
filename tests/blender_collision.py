"""Run inside Blender; controlled intersecting and separated triangles."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"engine"))
import numpy as np
from collisions import overlaps
v=np.array([[0,0,0],[1,0,0],[0,1,0],[.2,.2,-1],[.2,.2,1],[.8,.2,0]],float)
regions={"arm.L":np.array([[0,1,2]]),"arm.R":np.array([[3,4,5]])}
assert overlaps(v,regions)=={"arm.L | arm.R":1},overlaps(v,regions)
v[3:]+=10
assert overlaps(v,regions)=={}
print("COLLISION_TEST PASS",flush=True)
from types import SimpleNamespace
from collisions import audit
# Six triangles per region. They are spatially separated in rest;
# the synthetic pose moves the second region into the first.
a=np.array([[0,0,0],[1,0,0],[0,1,0]],float)
b=np.array([[.2,.2,-1],[.2,.2,1],[.8,.2,0]],float)
v=np.concatenate([a+np.array([0,0,k*.001]) for k in range(6)]+[b+np.array([10,0,k*.001]) for k in range(6)])
t=np.arange(len(v)).reshape(-1,3)
primary=np.repeat([0,1],18)
bones=[SimpleNamespace(region="arm.L"),SimpleNamespace(region="arm.R")]
state={"pose":False}
def pose_set(_,changes):state["pose"]=bool(changes)
def poses(*_):return [("synthetic_crossing",[1])]
def evaluated(_):
    out=v.copy()
    if state["pose"]:out[18:,0]-=10
    return out
result=audit(None,None,v,t,primary,bones,1,pose_set,poses,evaluated,"strict")
assert result["status"]=="FLAGGED" and not result["passed"],result
assert not state["pose"]
print("STRICT_REJECTION_TEST PASS",flush=True)
