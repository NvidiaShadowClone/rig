"""The one list of accepted input types. Standard library only, shared by the launcher, windows and worker."""
import json, struct

EXTS=(".fbx",".glb",".gltf",".obj",".stl",".ply",".usd",".usda",".usdc",".usdz",".vrm",".blend")
LABELS=("FBX","GLB","GLTF","OBJ","STL","PLY","USD","VRM","BLEND")
PATTERN=" ".join("*"+e for e in EXTS)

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

def problem(path):
    """Return a plain message for a file that Blender would fail on silently or obscurely."""
    ext=path.suffix.lower()
    if ext==".ply":
        with open(path,"rb") as f:
            if f.readline(16).strip()!=b"ply":return "This is not a valid PLY file"
            for _ in range(1000):
                words=f.readline(4096).split()
                if words[:1]==[b"end_header"]:break
                if len(words)==3 and words[0]==b"element" and words[1] in (b"face",b"tristrips") and words[2]!=b"0":return None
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
