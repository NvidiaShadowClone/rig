"""Compare the exported GLB with the imported source model.

The GLB is read here with the standard library and NumPy, not reimported, so an
error shared by Blender's exporter and importer cannot hide itself. Findings are
warnings: this module never rejects a job.
"""
import json, struct
import numpy as np

SHIFT_LIMIT=.001   # share of body height
SAMPLES=1000
KINDS={5120:np.int8,5121:np.uint8,5122:np.int16,5123:np.uint16,5125:np.uint32,5126:np.float32}
WIDTHS={"SCALAR":1,"VEC2":2,"VEC3":3,"VEC4":4,"MAT4":16}

# ---- source side ----------------------------------------------------------
def stem(path):
    name=path.replace("\\","/").rsplit("/",1)[-1]
    return name.rsplit(".",1)[0] if "." in name else name

def tree_images(tree,seen):
    if tree is None or tree in seen:return
    seen.append(tree)
    for node in tree.nodes:
        if node.type=="TEX_IMAGE" and node.image:yield node.image
        elif node.type=="GROUP":yield from tree_images(node.node_tree,seen)

def fingerprint(meshes,data):
    """Describe every mesh once its transforms are baked. data maps object to (vertices, edges, triangles)."""
    result=[]
    for o in meshes:
        v,_,t=data[o]
        slots=np.zeros(len(o.data.polygons),np.int32)
        o.data.polygons.foreach_get("material_index",slots)
        # An empty or unused slot has nothing to export, so only used ones are compared.
        used=[o.data.materials[i] for i in np.unique(slots) if i<len(o.data.materials) and o.data.materials[i]]
        images={}
        for m in used:
            for img in tree_images(m.node_tree,[]):
                images.setdefault(img.name,dict(name=img.name,readable=bool(img.size[0]),
                    aliases=sorted({img.name,stem(img.name),stem(img.filepath or img.name)}-{""})))
        points=np.asarray(v)[np.unique(t)].astype(np.float32)
        result.append(dict(name=o.name,vertices=len(v),triangles=len(t),points=points,
            bounds=[points.min(0).tolist(),points.max(0).tolist()] if len(points) else None,
            uv_layers=[x.name for x in o.data.uv_layers],colours=[x.name for x in o.data.color_attributes],
            material_slots=[m.name if m else None for m in o.data.materials],
            materials=sorted({m.name for m in used}),images=list(images.values())))
    return result

def take(meshes,data):
    """fingerprint(), but a failure is kept for check() to report instead of stopping the job."""
    try:return fingerprint(meshes,data)
    except Exception as exc:return exc

# ---- GLB side -------------------------------------------------------------
class Reader:
    def __init__(self,path):
        with open(path,"rb") as stream:raw=stream.read()
        if len(raw)<20 or raw[:4]!=b"glTF":raise ValueError("not a binary glTF file")
        if struct.unpack_from("<I",raw,4)[0]!=2:raise ValueError("unsupported glTF version")
        self.doc=None;self.blob=b"";at=12
        while at+8<=len(raw):
            size,kind=struct.unpack_from("<I4s",raw,at)
            if at+8+size>len(raw):raise ValueError("the file is cut short")
            if kind==b"JSON":self.doc=json.loads(raw[at+8:at+8+size])
            elif kind==b"BIN\0" and not self.blob:self.blob=memoryview(raw)[at+8:at+8+size]
            at+=8+size
        if self.doc is None:raise ValueError("no JSON chunk")
        packed={"KHR_draco_mesh_compression","EXT_meshopt_compression"}&set(self.doc.get("extensionsRequired",[]))
        if packed:raise ValueError("compressed geometry is not supported: "+", ".join(sorted(packed)))

    def get(self,key):return self.doc.get(key,[])

    def rows(self,view,start,kind,count,width):
        view=self.get("bufferViews")[view]
        if self.get("buffers")[view["buffer"]].get("uri"):raise ValueError("data is stored outside the GLB")
        step=np.dtype(kind).itemsize*width
        stride=view.get("byteStride") or step
        start+=view.get("byteOffset",0)
        if count and start+stride*(count-1)+step>len(self.blob):raise ValueError("an accessor runs past the end of the file")
        return np.ndarray((count,width),np.dtype(kind).newbyteorder("<"),self.blob,start,(stride,np.dtype(kind).itemsize))

    def accessor(self,index):
        a=self.get("accessors")[index]
        kind=KINDS[a["componentType"]];width=WIDTHS[a["type"]]
        if "bufferView" in a:values=self.rows(a["bufferView"],a.get("byteOffset",0),kind,a["count"],width).copy()
        else:values=np.zeros((a["count"],width),kind)   # allowed: all zero until sparse values are applied
        if "sparse" in a:
            s=a["sparse"];ix=s["indices"];new=s["values"]
            at=self.rows(ix["bufferView"],ix.get("byteOffset",0),KINDS[ix["componentType"]],s["count"],1)[:,0]
            values[at]=self.rows(new["bufferView"],new.get("byteOffset",0),kind,s["count"],width)
        if a.get("normalized") and kind is not np.float32:
            values=np.maximum(values/float(np.iinfo(kind).max),-1.)
        return values

    def worlds(self):
        """World matrix of every node that belongs to the scene."""
        nodes=self.get("nodes")
        if self.get("scenes"):roots=self.doc["scenes"][self.doc.get("scene",0)].get("nodes",[])
        else:roots=sorted(set(range(len(nodes)))-{c for n in nodes for c in n.get("children",[])})
        result={};stack=[(i,np.eye(4)) for i in roots]
        while stack:
            i,parent=stack.pop()
            if i in result:raise ValueError("a node has two parents")
            result[i]=parent@local(nodes[i])
            stack+=[(c,result[i]) for c in nodes[i].get("children",[])]
        return result

    def images_of(self,material):
        """Names of the images a material really uses; unnamed ones are None."""
        found=set()
        def walk(value):
            if isinstance(value,dict):
                for key,x in value.items():
                    if key.lower().endswith("texture") and isinstance(x,dict) and "index" in x:
                        texture=self.get("textures")[x["index"]]
                        source=texture.get("source")
                        for extra in texture.get("extensions",{}).values():source=extra.get("source",source)
                        if source is not None:found.add(source)
                    walk(x)
        walk(material)
        result=[]
        for i in sorted(found):
            image=self.get("images")[i]
            if "bufferView" in image and not self.get("bufferViews")[image["bufferView"]].get("byteLength"):continue
            uri=image.get("uri","")
            result.append((i,image.get("name") or (stem(uri) if uri and not uri.startswith("data:") else None)))
        return result

def local(node):
    if "matrix" in node:return np.array(node["matrix"],float).reshape(4,4).T
    x,y,z,w=node.get("rotation",(0,0,0,1))
    m=np.eye(4)
    m[:3,:3]=np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                       [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])*np.array(node.get("scale",(1,1,1)))
    m[:3,3]=node.get("translation",(0,0,0))
    return m

def rest_points(reader,attributes,node,world,worlds):
    """Vertices as a viewer shows them before any animation, in Blender's Z-up axes."""
    v=reader.accessor(attributes["POSITION"]).astype(float)
    if "skin" in node and "JOINTS_0" in attributes and "WEIGHTS_0" in attributes:
        skin=reader.get("skins")[node["skin"]]
        m=np.stack([worlds[j] for j in skin["joints"]])
        if "inverseBindMatrices" in skin:
            m=m@reader.accessor(skin["inverseBindMatrices"]).reshape(-1,4,4).transpose(0,2,1)[:len(m)]
        out=np.zeros_like(v);total=np.zeros(len(v));k=0
        while f"JOINTS_{k}" in attributes and f"WEIGHTS_{k}" in attributes:
            joints=reader.accessor(attributes[f"JOINTS_{k}"]).astype(int)
            weights=reader.accessor(attributes[f"WEIGHTS_{k}"]).astype(float)
            for c in range(4):
                j=joints[:,c]
                out+=weights[:,c,None]*(np.einsum("nij,nj->ni",m[j,:3,:3],v)+m[j,:3,3])
                total+=weights[:,c]
            k+=1
        v=out/np.where(total>0,total,1)[:,None]
    else:v=v@world[:3,:3].T+world[:3,3]
    return np.stack([v[:,0],-v[:,2],v[:,1]],1)

def read_glb(path):
    """One record per mesh node: rest points used by triangles, and what is attached to them."""
    reader=Reader(path);worlds=reader.worlds();result=[]
    for i in sorted(worlds):
        node=reader.get("nodes")[i]
        if "mesh" not in node:continue
        mesh=reader.get("meshes")[node["mesh"]]
        points=[];triangles=0;uv=[];colours=[];materials=set();images={}
        for p in mesh["primitives"]:
            attributes=p.get("attributes",{});mode=p.get("mode",4)
            if "POSITION" not in attributes or mode not in (4,5,6):continue
            count=reader.get("accessors")[attributes["POSITION"]]["count"]
            index=reader.accessor(p["indices"])[:,0].astype(np.int64) if "indices" in p else np.arange(count)
            triangles+=len(index)//3 if mode==4 else max(len(index)-2,0)
            points.append(rest_points(reader,attributes,node,worlds[i],worlds)[np.unique(index)])
            uv.append(sum(k.startswith("TEXCOORD_") for k in attributes))
            colours.append(sum(k.startswith("COLOR_") for k in attributes))
            if "material" in p:
                material=reader.get("materials")[p["material"]]
                materials.add(material.get("name",""))
                images.update(reader.images_of(material))
        # The weakest primitive decides: a UV set missing from one part is a loss.
        if points:result.append(dict(name=node.get("name") or mesh.get("name") or "",points=np.concatenate(points),
            triangles=triangles,uv=min(uv),colours=min(colours),materials=materials,images=list(images.values())))
    return result

# ---- comparison -----------------------------------------------------------
def nearest(points,cloud,start):
    """Exact distance from each point to the closest cloud vertex, by a widening window on one sorted axis."""
    axis=int(np.argmax(np.ptp(cloud,axis=0)))
    cloud=cloud[np.argsort(cloud[:,axis],kind="stable")];keys=cloud[:,axis]
    result=np.empty(len(points))
    for i,p in enumerate(points):
        radius=start
        while True:
            a,b=np.searchsorted(keys,(p[axis]-radius,p[axis]+radius))
            best=np.sqrt(((cloud[a:b]-p)**2).sum(1).min()) if b>a else np.inf
            if best<=radius or b-a==len(cloud):break
            radius*=4
        result[i]=best
    return result

def rest_shift(a,b,height):
    """Largest distance both ways, or change of the bounding box, as a share of height.

    Every vertex is screened with a grid whose cells are smaller than the limit. Distances are
    measured for a sample of all vertices and a sample of those without a partner in their cell.
    """
    if not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError("rest pose has non-finite positions")
    limit=height*SHIFT_LIMIT
    def pick(x):return x[np.unique(np.linspace(0,len(x)-1,min(len(x),SAMPLES),dtype=int))]
    def cells(x):
        c=np.clip(np.floor((x-a.min(0))*(np.sqrt(3)/limit)),-2**20,2**20-1).astype(np.int64)+2**20
        return c[:,0]<<42|c[:,1]<<21|c[:,2]
    ca,cb=cells(a),cells(b)
    def far(x,own,other,cloud):
        alone=x[~np.isin(own,other)]
        return nearest(np.concatenate([pick(x),pick(alone)]) if len(alone) else pick(x),cloud,limit).max()
    # A slide along a dense surface keeps vertices near others; the bounding box still moves.
    box=max(np.linalg.norm(a.min(0)-b.min(0)),np.linalg.norm(a.max(0)-b.max(0)))
    return tuple(float(x/height) for x in (far(a,ca,cb,b),far(b,cb,ca,a),box))

def lost_images(images,exported):
    """Match by name. The exporter may use the file name, or join the names of images it packs together."""
    free=list(exported);lost=[]
    for img in sorted(images,key=lambda x:len(x["aliases"])):
        exact=next((n for n in free if n in img["aliases"]),None)
        if exact is not None:free.remove(exact);continue
        if any(n and f"-{a}-" in f"-{n}-" and n!=a for n in exported for a in img["aliases"]):continue
        if None in free:free.remove(None);continue
        lost.append(img["name"])
    return lost

def compare(source,parts,rotation,height):
    table=[];warnings=[];worst=0.
    turn=np.eye(3) if rotation is None else np.asarray(rotation,float)
    left=list(parts)
    def row(mesh,check,before,after,problem):
        table.append(dict(mesh=mesh,check=check,source=before,exported=after,status="WARNING" if problem else "PASS"))
        if problem:warnings.append(f"Exported GLB, mesh {mesh}: {problem}")
    for s in source:
        name=s["name"]
        if not s["triangles"]:continue
        part=next((p for p in left if p["name"]==name),None)
        if part is None:
            row(name,"mesh","present","missing","the mesh is missing");continue
        left=[p for p in left if p is not part]
        out,back,box=rest_shift(s["points"].astype(float)@turn.T,part["points"],height)
        shift=max(out,back,box);worst=max(worst,shift)
        row(name,"rest position","0",dict(source_to_export=out,export_to_source=back,bounding_box=box),
            shift>SHIFT_LIMIT and f"the rest pose is off by {shift:.2%} of body height")
        a,b=s["triangles"],part["triangles"]
        row(name,"triangles",a,b,a!=b and f"{b} triangles instead of {a}")
        for check,a,b in (("UV sets",len(s["uv_layers"]),part["uv"]),("colour attributes",len(s["colours"]),part["colours"])):
            row(name,check,a,b,b<a and f"{b} {check} instead of {a}")
        gone=sorted(set(s["materials"])-part["materials"])
        row(name,"materials",s["materials"],sorted(part["materials"]),gone and "lost material "+", ".join(gone))
        blank=[x["name"] for x in s["images"] if not x["readable"]]
        gone=lost_images([x for x in s["images"] if x["readable"]],part["images"])
        problem=[]
        if gone:problem.append("lost image "+", ".join(gone))
        if blank:problem.append("source image could not be read: "+", ".join(blank))
        row(name,"images",[x["name"] for x in s["images"]],[n or "(unnamed)" for n in part["images"]],"; ".join(problem))
    for p in left:row(p["name"],"mesh","absent","present","this mesh is not in the source")
    return dict(status="WARNING" if warnings else "PASS",max_rest_shift=worst,limit=SHIFT_LIMIT,table=table,warnings=warnings)

def check(path,source,rotation,height):
    """Never raises: a comparison that cannot be made is itself a warning."""
    try:
        if isinstance(source,Exception):raise source
        return compare(source,read_glb(path),rotation,height)
    except Exception as exc:
        reason=f"{type(exc).__name__}: {exc}"
        return dict(status="NOT_CHECKED",reason=reason,table=[],warnings=["Exported GLB was not compared with the source: "+reason])

def summary(source):
    """The fingerprint without its point cloud, for report.json."""
    return [] if isinstance(source,Exception) else [{k:v for k,v in s.items() if k!="points"} for s in source]
