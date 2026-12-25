"""Local integration suite. Uses Blender installed on the machine."""
import argparse,sys,json,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from autorig import find_blender,run_job
p=argparse.ArgumentParser(description=__doc__)
p.add_argument("--blender",default=find_blender())
p.add_argument("--output",type=Path,default=ROOT/"regression-output")
p.add_argument("--quick",action="store_true",help="Skip the denser 51-bone fixture")
p.add_argument("--only",nargs="+",metavar="CASE",help="Run only these cases")
args=p.parse_args()
if not args.blender:p.error("Blender executable not found")
cases=[("T",ROOT/"examples/mannequin_T.glb","auto",21,True),
       ("A",ROOT/"examples/mannequin_A.glb","auto",21,True),
       ("layer",ROOT/"examples/mannequin_layer.glb","auto",21,True),
       ("rotated",ROOT/"tests/fixtures/mannequin_rotated.glb","auto",21,True),
       ("reverse_heading",ROOT/"tests/fixtures/mannequin_reverse.glb","auto",21,True),
       ("sphere",ROOT/"tests/fixtures/sphere.glb","auto",0,False),
       ("required_hands_missing",ROOT/"examples/mannequin_T.glb","required",0,False)]
if not args.quick:cases.append(("fingers",ROOT/"examples/mannequin_fingers.glb","required",51,True))
cases=[(*c,None) for c in cases]
cases.append(("manual_hotspot",ROOT/"examples/mannequin_T.glb","auto",21,True,ROOT/"examples/markers/mannequin_T.adjusted.json"))
cases.append(("invalid_hotspot",ROOT/"examples/mannequin_T.glb","auto",0,False,ROOT/"tests/fixtures/invalid_marker.json"))
if args.only:
    unknown=set(args.only)-{c[0] for c in cases}
    if unknown:p.error("Unknown case: "+", ".join(sorted(unknown)))
    cases=[c for c in cases if c[0] in args.only]
summary=[]
for name,source,hands,n,expect,markers in cases:
    print("CASE",name,flush=True)
    dest,r=run_job(args.blender,source,args.output,["blend","fbx","glb"],hands=hands,collision="strict",markers=markers)
    ok=r.get("status")=="PASS"
    matched=ok==expect and (not expect or (r.get("fit",{}).get("bone_count")==n and len(r.get("export_verification",[]))==3 and r.get("control_validation",{}).get("passed") is True))
    if not expect:matched &= not any((dest/f"character.{x}").exists() for x in ("blend","fbx","glb"))
    summary.append({"case":name,"expected":"PASS" if expect else "FAIL","actual":r.get("status"),"matched":matched,"job":str(dest)})
args.output.mkdir(parents=True,exist_ok=True)
(args.output/"regression-summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
print(json.dumps(summary,indent=2))
sys.exit(0 if all(x["matched"] for x in summary) else 1)
