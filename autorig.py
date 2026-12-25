#!/usr/bin/env python3
"""Local launcher and batch CLI; Python standard library only."""
import argparse, os, shutil, sys, json, subprocess, threading, time
from pathlib import Path
from datetime import datetime
import re, uuid
from resources import worker_count,worker_env

ROOT=Path(__file__).resolve().parent
EXTS={".glb",".gltf",".fbx",".obj",".stl"}
TESTED_BLENDER=(4,3)
JOB_TIMEOUT=60*60

def blender_rank(path):
    """Sort key: the tested release, then the same major version, then the newest."""
    version=tuple(int(n) for n in re.findall(r"\d+",Path(path).parent.name))
    return version[:2]==TESTED_BLENDER,version[:1]==TESTED_BLENDER[:1],version

def find_blender():
    paths=[os.environ.get("BLENDER_PATH"),shutil.which("blender")]
    if sys.platform=="win32":
        for base in [os.environ.get("ProgramFiles"),os.environ.get("ProgramFiles(x86)"),os.environ.get("LOCALAPPDATA")]:
            if base:
                for parent in [Path(base)/"Blender Foundation",Path(base)/"Programs"/"Blender Foundation"]:
                    if parent.exists():
                        paths.extend(str(p) for p in sorted(parent.glob("Blender*/blender.exe"),key=blender_rank,reverse=True))
    elif sys.platform=="darwin": paths.append("/Applications/Blender.app/Contents/MacOS/Blender")
    return next((str(Path(p).resolve()) for p in paths if p and Path(p).is_file()),"")

def model_files(paths):
    seen=set()
    for raw in paths:
        p=Path(raw).expanduser().resolve()
        for f in sorted(p.iterdir()) if p.is_dir() else [p]:
            if f.is_file() and f.suffix.lower() in EXTS and f not in seen:
                seen.add(f); yield f

def create_job(output,source):
    safe=re.sub(r"[^a-zA-Z0-9_-]","_",source.stem)[:60] or "character"
    dest=output/(safe+"_"+datetime.now().strftime("%Y%m%d_%H%M%S")+"_"+uuid.uuid4().hex[:6])
    dest.mkdir(parents=True,exist_ok=False); return dest

def command(blender,source,dest,formats,method="auto",validation="strict",threads=0,hands="auto",orientation="auto",collision="strict",markers=None,rig="controls",rigid=(),ignore=()):
    cmd=[str(blender),"--background","--factory-startup","--disable-autoexec","-t",str(worker_count(threads)),
            "--python-exit-code","1","--python",str(ROOT/"engine"/"worker.py"),"--",
            "--input",str(source),"--output",str(dest),"--formats",*formats,
            "--method",method,"--validation",validation,"--hands",hands,"--orientation",orientation,"--collision",collision,"--rig",rig]
    if markers:cmd+=["--markers",str(markers)]
    # One token each, so a name may start with a dash.
    return cmd+["--rigid="+r for r in rigid]+["--ignore="+i for i in ignore]

def list_parts(blender,source,rigid=(),ignore=(),timeout=JOB_TIMEOUT):
    """Print the objects in one model without rigging it."""
    cmd=command(blender,source,source.parent,["glb"],rigid=rigid,ignore=ignore)+["--list-parts"]
    print(source)
    try:
        p=subprocess.run(cmd,env=worker_env(),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding="utf-8",
                         errors="replace",timeout=timeout or None,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    except subprocess.TimeoutExpired:
        print("  Blender was stopped at the time limit"); return 1
    lines=[x[10:] for x in p.stdout.splitlines() if x.startswith("AUTORIG | ")]
    for x in lines or p.stdout.splitlines()[-5:]:print("  "+x.removeprefix("PART "))
    return p.returncode

def get_report(dest,code):
    path=dest/"report.json"
    try:
        data=json.loads(path.read_text(encoding="utf-8"))
        if data.get("status")=="PASS" and code==0 and data.get("exports") and all((dest/f).stat().st_size>0 for f in data["exports"]):
            return data
        if data.get("status")=="PASS":
            data["status"]="FAIL"; data["error"]="Worker exit or export verification failed"
            data["exports"]=[]
    except (ValueError,OSError):
        data={"status":"FAIL","error":"Blender exited without a complete report"}
    # Fail closed even after an interrupted or partial export.
    for f in ("character.blend","character.fbx","character.glb"):
        (dest/f).unlink(missing_ok=True)
    shutil.rmtree(dest/".staging",ignore_errors=True)
    path.write_text(json.dumps(data,indent=2),encoding="utf-8")
    return data

def run_job(blender,source,output,formats,method="auto",validation="strict",threads=0,emit=print,on_process=None,hands="auto",orientation="auto",collision="strict",markers=None,rig="controls",timeout=JOB_TIMEOUT,rigid=(),ignore=()):
    """timeout is in seconds for each Blender run; 0 waits forever."""
    threads=worker_count(threads)
    dest=create_job(output,source)
    emit("JOB "+str(dest))
    cmd=command(blender,source,dest,formats,method,validation,threads,hands,orientation,collision,markers,rig,rigid,ignore)
    # No shell, no network requests. Keep log outside worker's empty directory check.
    log=dest.parent/(dest.name+".log")
    with log.open("w",encoding="utf-8") as stream:
        recovered=False
        expired=threading.Event()
        for attempt in range(2):
            stage=""
            try:
                p=subprocess.Popen(cmd,env=worker_env(),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,
                                   encoding="utf-8",errors="replace",
                                   creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
                if on_process: on_process(p)
                def expire(process=p):
                    if process.poll() is None:expired.set();process.kill()
                timer=threading.Timer(timeout,expire) if timeout else None
                if timer:timer.daemon=True;timer.start()
                try:
                    for line in p.stdout:
                        stream.write(line); stream.flush()
                        if line.startswith("AUTORIG | "):
                            stage=line.rstrip()
                            emit(stage)
                    code=p.wait()
                finally:
                    if timer:timer.cancel()
                    if p.poll() is None: p.kill(); p.wait()
                    p.stdout.close()
                    if on_process: on_process(None)
            except OSError as exc:
                code=1; emit(str(exc))
            # Only recover from a native crash during heat binding. Never
            # retry a normal validation rejection or an interrupted export.
            crash=code in (-11,-9,-6,134,137,139,3221225477,3221225495,3221225725)
            if (attempt or method!="auto" or not crash or expired.is_set() or
                    stage!="AUTORIG | Generating Blender heat weights" or any(dest.iterdir())):
                break
            recovered=True
            note="Blender stopped during heat binding. Retrying with geometry weights and one thread."
            stream.write(note+"\n")
            emit("AUTORIG | "+note)
            cmd=command(blender,source,dest,formats,"geometry",validation,1,hands,orientation,collision,markers,rig,rigid,ignore)
    data=get_report(dest,code)
    if expired.is_set() and data["status"]!="PASS":
        data["error"]=f"Blender was stopped at the {timeout/60:g} minute time limit. Last step: "+(stage.removeprefix("AUTORIG | ") or "starting")
        (dest/"report.json").write_text(json.dumps(data,indent=2),encoding="utf-8")
    if recovered:
        data.setdefault("warnings",[]).append(note)
        data["recovery"]="geometry_after_heat_exit"
        (dest/"report.json").write_text(json.dumps(data,indent=2),encoding="utf-8")
    log.replace(dest/"blender.log")
    try:
        from report_view import write_report
        write_report(dest,data)
    except Exception as exc:emit("Report preview unavailable: "+str(exc))
    for warning in data.get("warnings",[]):emit("Note — "+warning)
    emit(data["status"]+" | "+data.get("error",data.get("selected_method","")))
    return dest,data

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs",nargs="*",help="Files or folders")
    parser.add_argument("--blender",default=find_blender())
    parser.add_argument("--output",type=Path,default=ROOT/"output")
    parser.add_argument("--formats",nargs="+",choices=["blend","fbx","glb"],default=["blend","fbx","glb"])
    parser.add_argument("--method",choices=["auto","geometry","heat"],default="auto")
    parser.add_argument("--validation",choices=["strict","relaxed"],default="strict")
    parser.add_argument("--threads",type=int,default=0,help="Blender CPU threads, 0 for automatic sizing")
    parser.add_argument("--timeout",type=float,default=JOB_TIMEOUT/60,help="Minutes allowed per Blender run, 0 for no limit")
    parser.add_argument("--hands",choices=["auto","required","body"],default="auto")
    parser.add_argument("--orientation",choices=["auto","preserve"],default="auto")
    parser.add_argument("--collision",choices=["report","strict","off"],default="strict")
    parser.add_argument("--markers",type=Path,help="Optional joint-marker JSON for exactly one input")
    parser.add_argument("--rig",choices=["controls","deform"],default="controls")
    parser.add_argument("--rigid",action="append",default=[],metavar="OBJECT[=BONE]",help="Keep a separate object stiff on one bone; repeatable, * is a wildcard")
    parser.add_argument("--ignore",action="append",default=[],metavar="OBJECT",help="Leave an object out of fitting and exports; repeatable, * is a wildcard")
    parser.add_argument("--list-parts",action="store_true",help="Print the objects in each file with a suggested treatment, without rigging")
    parser.add_argument("--edit-markers",type=Path,help="Open an interactive marker editor for one model; specify --markers for output")
    parser.add_argument("--gui",action="store_true")
    args=parser.parse_args()
    if args.edit_markers:
        if not args.blender or not Path(args.blender).is_file():parser.error("Blender 4.x not found")
        src=args.edit_markers.resolve()
        if not src.is_file():parser.error("Marker editor input missing")
        dest=(args.markers or src.with_suffix(".vlz-markers.json")).resolve()
        return subprocess.call([args.blender,"--factory-startup","--disable-autoexec","--python",str(ROOT/"engine"/"marker_editor.py"),"--","--input",str(src),"--output",str(dest)])
    if args.gui or not args.inputs:
        from quick import launch
        launch(args.inputs); return 0
    if not args.blender or not Path(args.blender).is_file(): parser.error("Blender 4.x not found; specify --blender")
    items=list(model_files(args.inputs))
    if not items: parser.error("No supported input files")
    if args.list_parts:return int(any([list_parts(args.blender,p,args.rigid,args.ignore,max(0,args.timeout)*60) for p in items]))
    if args.markers and (len(items)!=1 or not args.markers.is_file()):parser.error("A marker document requires exactly one input and an existing JSON file")
    if args.rig=="controls" and "blend" not in args.formats:print("Note: native IK controls are available only in BLEND. Use --formats blend fbx glb to retain them.")
    args.output=args.output.resolve(); args.output.mkdir(parents=True,exist_ok=True)
    failed=0
    for p in items:
        _,data=run_job(args.blender,p,args.output,args.formats,args.method,args.validation,args.threads,hands=args.hands,orientation=args.orientation,collision=args.collision,markers=args.markers,rig=args.rig,timeout=max(0,args.timeout)*60,rigid=args.rigid,ignore=args.ignore)
        failed+=data["status"]!="PASS"
    print(f"Batch complete: {len(items)-failed} accepted, {failed} rejected.")
    return int(failed>0)
if __name__=="__main__": sys.exit(main())
