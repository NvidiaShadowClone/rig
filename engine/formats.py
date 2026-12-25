"""The one list of accepted input types. Standard library only, shared by the launcher, windows and worker."""
import json, struct

EXTS=(".fbx",".glb",".gltf",".obj",".stl",".ply",".usd",".usda",".usdc",".usdz",".vrm",".blend")
LABELS=("FBX","GLB","GLTF","OBJ","STL","PLY","USD","VRM","BLEND")
PATTERN=" ".join("*"+e for e in EXTS)

# Kept under 98 characters so that the main window shows them whole.
BLEND_SKELETON="BLEND file has a skeleton. Export it as FBX or GLB to keep the rig, or remove the armature"
BLEND_LINKED="BLEND file links meshes from another file. Make them local in Blender and save a copy"
BLEND_MODIFIED="BLEND file has modifiers or shape keys on a mesh. Apply them in Blender and save a copy"
BLEND_EMPTY="BLEND file has no visible mesh in its active scene"
BLEND_NOT_MESH="BLEND file has no visible mesh. Convert curves and text to meshes and make instances real"
USD_UNREADABLE="This Blender build cannot read USD units and frame rate. Export the model as GLB or FBX"

def unsupported(path):
    return "Cannot open "+(path.suffix.lower()+" files" if path.suffix else "a file with no file extension")+". Supported inputs: "+", ".join(LABELS)

def unreadable(path,exc):
    lines=str(exc).strip().splitlines()
    detail=lines[0].removeprefix("Error:").strip() if lines else ""
    return f"Blender could not read this {path.suffix[1:].upper()} file"+(": "+detail if detail else "")

def notes(path):
    """Warnings that apply to every file of this type."""
    if path.suffix.lower()==".vrm":
        return ["VRM expressions, spring bones, toon materials and licence terms are not carried into the exports."]
    return []

def ignored(objects):
    """Warn about visible BLEND objects that look like geometry but are not meshes."""
    names=[o.name for o in objects if o.type in ("CURVE","CURVES","SURFACE","META","FONT","POINTCLOUD") or
           o.instance_type!="NONE"]
    if not names:return []
    shown=", ".join(names[:5])+(f" and {len(names)-5} more" if len(names)>5 else "")
    return ["Not used because they are not plain meshes: "+shown+". Convert them to meshes or make instances real in Blender to include them."]

def frame_rate(rate):
    """Split time codes per second into Blender's whole fps and its divisor."""
    fps=min(32767,max(1,round(rate)))
    return fps,fps/rate

def problem(path):
    """Return a plain message for a file that Blender would fail on silently or obscurely."""
    ext=path.suffix.lower()
    if ext==".ply":
        with open(path,"rb") as f:
            if f.readline(16).strip()!=b"ply":return "This is not a valid PLY file"
            for _ in range(1000):
                line=f.readline(4096);words=line.split()
                if not line:return "This is not a valid PLY file"
                if words[:1]==[b"end_header"]:break
                if len(words)==3 and words[0]==b"element" and words[1] in (b"face",b"tristrips") and words[2]!=b"0":return None
            else:return None  # Very long header: let Blender decide.
        return "This PLY file has points only. AutoRig needs a mesh with faces"
    if ext==".vrm":
        # A VRM file is a binary glTF 2.0 container whose first chunk is JSON.
        try:
            with open(path,"rb") as f:
                magic,version,_=struct.unpack("<4sII",f.read(12))
                size,kind=struct.unpack("<I4s",f.read(8))
                if magic==b"glTF" and version==2 and kind==b"JSON" and size<=path.stat().st_size and isinstance(json.loads(f.read(size)),dict):return None
        except (struct.error,ValueError):pass
        return "This is not a valid VRM file"
    return None
