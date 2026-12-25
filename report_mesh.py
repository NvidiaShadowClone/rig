"""Skinned character view for report.html, read from character.glb with the standard library only."""
import array, base64, html, json, math, re, struct, sys
from itertools import chain
from pathlib import Path

MAX_VERTICES=20000     # Larger meshes are thinned for the page. The exported files are never changed.
MAX_TRIANGLES=45000
MAX_SOURCE=2000000     # Do not try to read meshes beyond this many vertices.
KINDS={5121:("B",255),5123:("H",65535),5125:("I",0),5126:("f",0)}
WIDTHS={"SCALAR":1,"VEC3":3,"VEC4":4,"MAT4":16}

def encode(kind,values):
    data=array.array(kind,values)
    if sys.byteorder=="big":data.byteswap()
    return base64.b64encode(data.tobytes()).decode("ascii")

def decode(text,kind):
    data=array.array(kind);data.frombytes(base64.b64decode(text))
    if sys.byteorder=="big":data.byteswap()
    return data

def read_glb(path):
    raw=Path(path).read_bytes()
    if len(raw)<20 or raw[:4]!=b"glTF":raise ValueError("not a GLB file")
    size,kind=struct.unpack_from("<I4s",raw,12)
    if kind!=b"JSON":raise ValueError("no JSON chunk")
    doc=json.loads(raw[20:20+size]);start=20+size
    size,kind=struct.unpack_from("<I4s",raw,start)
    if kind!=b"BIN\0":raise ValueError("no binary chunk")
    return doc,raw[start+8:start+8+size]

def accessor(doc,blob,index):
    a=doc["accessors"][index]
    if "sparse" in a:raise ValueError("sparse accessors are not supported")
    kind,top=KINDS[a["componentType"]];width=WIDTHS[a["type"]];count=a["count"]
    view=doc["bufferViews"][a["bufferView"]]
    if not 0<count<=MAX_SOURCE*6:raise ValueError("unusable element count")
    item=array.array(kind).itemsize*width;step=view.get("byteStride") or item
    first=view.get("byteOffset",0)+a.get("byteOffset",0);end=first+step*(count-1)+item
    if first<0 or step<item or end>len(blob):raise ValueError("data runs past the end of the file")
    data=array.array(kind)
    data.frombytes(blob[first:end] if step==item else b"".join(blob[first+i*step:first+i*step+item] for i in range(count)))
    if sys.byteorder=="big":data.byteswap()
    if kind=="f" and not all(map(math.isfinite,data)):raise ValueError("non-finite values")
    return data,(top if a.get("normalized") else 0)

# Matrices are glTF style: 16 numbers, column by column.
def multiply(a,b):
    return [sum(a[k*4+r]*b[c*4+k] for k in range(4)) for c in range(4) for r in range(4)]

def local_matrix(node):
    if "matrix" in node:return [float(x) for x in node["matrix"]]
    x,y,z,w=node.get("rotation",(0,0,0,1));s=node.get("scale",(1,1,1));t=node.get("translation",(0,0,0))
    r=((1-2*(y*y+z*z),2*(x*y+z*w),2*(x*z-y*w)),(2*(x*y-z*w),1-2*(x*x+z*z),2*(y*z+x*w)),(2*(x*z+y*w),2*(y*z-x*w),1-2*(x*x+y*y)))
    return [v for i in range(3) for v in (r[i][0]*s[i],r[i][1]*s[i],r[i][2]*s[i],0.)]+[*map(float,t),1.]

def scene_nodes(doc):
    """World matrix and parent of every node, parents first."""
    nodes=doc["nodes"];parent={}
    for i,n in enumerate(nodes):
        for c in n.get("children",()):
            if c in parent:raise ValueError("node has two parents")
            parent[c]=i
    world={};todo=[i for i in range(len(nodes)) if i not in parent]
    while todo:
        i=todo.pop();m=local_matrix(nodes[i])
        world[i]=multiply(world[parent[i]],m) if i in parent else m
        todo+=nodes[i].get("children",())
    if len(world)!=len(nodes):raise ValueError("node loop")
    return world,parent

def zup(x,y,z):return (x,-z,y)

def quantise(pairs):
    """Strongest four influences as bytes that sum to 255."""
    pairs=sorted(pairs,key=lambda p:-p[1])[:4];total=sum(w for _,w in pairs)
    if total<=1e-8:return (0,0,0,0),(0,0,0,0)
    w=[round(255*x/total) for _,x in pairs];w[0]+=255-sum(w);pad=(0,)*(4-len(w))
    return tuple(j for j,_ in pairs)+pad,tuple(w)+pad

def cluster(points,skins,tris,cell):
    """Vertex clustering (Rossignac and Borrel 1993): one real vertex per grid cell and strongest bone.

    Keeping the bone in the key stops close but separate parts, such as two thighs, from merging.
    A cell of 0 only joins exact duplicates.
    """
    seen={};keep=[];lookup=[]
    for i,(p,s) in enumerate(zip(points,skins)):
        key=(p,s) if not cell else (math.floor(p[0]/cell),math.floor(p[1]/cell),math.floor(p[2]/cell),s[0][0] if s[1][0] else -1)
        j=seen.get(key)
        if j is None:j=seen[key]=len(keep);keep.append(i)
        lookup.append(j)
    out={}
    for a,b,c in tris:
        a,b,c=lookup[a],lookup[b],lookup[c]
        if a!=b and b!=c and a!=c:out.setdefault((min(a,b,c),a+b+c,max(a,b,c)),(a,b,c))
    return keep,list(out.values())

def thin(points,skins,tris):
    keep,out=cluster(points,skins,tris,0);reduced=False
    if len(keep)>MAX_VERTICES or len(out)>MAX_TRIANGLES:
        area=0.
        for a,b,c in tris:
            p,q,r=points[a],points[b],points[c];u=[q[k]-p[k] for k in range(3)];v=[r[k]-p[k] for k in range(3)]
            area+=math.hypot(u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0])/2
        cell=max(math.sqrt(area/MAX_VERTICES),1e-9);reduced=True
        for _ in range(60):
            keep,out=cluster(points,skins,tris,cell)
            if len(keep)<=MAX_VERTICES and len(out)<=MAX_TRIANGLES:break
            cell*=1.12
        else:raise ValueError("mesh could not be thinned")
    if not out:raise ValueError("no triangles")
    return keep,out,reduced

def cross(a,b):return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])

def test_poses(bones):
    """Preset poses as [bone, world axis, degrees], and the facing direction along Y."""
    at={}
    for i,b in enumerate(bones):
        name=re.sub(r"[^a-z]","",b["name"].split(":")[-1].lower().replace(".","_").replace("left","l_").replace("right","r_"))
        at.setdefault(name,i)
    def find(*names):return next((at[n] for n in names if n in at),None)
    def along(a,b):return [q-p for p,q in zip(bones[a]["head"],bones[b]["head"])]
    limbs=[]
    for s in "lr":
        limbs.append({"arm":find("upperarm"+s,s+"upperarm",s+"arm"),"fore":find("forearm"+s,"lowerarm"+s,s+"forearm",s+"lowerarm"),
            "hand":find("hand"+s,s+"hand"),"thigh":find("thigh"+s,s+"upperleg",s+"upleg"),"shin":find("shin"+s,"calf"+s,s+"lowerleg",s+"leg"),
            "foot":find("foot"+s,s+"foot"),"toe":find("toe"+s,"ball"+s,s+"toes",s+"toebase")})
    front=0.
    for q in limbs:
        if None not in (q["foot"],q["toe"]):front+=along(q["foot"],q["toe"])[1]
    front=1 if front>0 else -1;ahead=(0,front,0)
    up,squat,bend,turn=[],[],[],[]
    def hinge(out,bone,axis,degrees):
        size=math.hypot(*axis)
        if size>1e-6:out.append([bone,[round(x/size,6) for x in axis],round(degrees,3)])
    for q in limbs:
        if None not in (q["arm"],q["fore"]):
            d=along(q["arm"],q["fore"]);side=1 if d[0]>0 else -1
            hinge(up,q["arm"],(0,-side,0),75-math.degrees(math.atan2(d[2],abs(d[0]))))
        if None not in (q["fore"],q["hand"]):hinge(bend,q["fore"],cross(along(q["fore"],q["hand"]),ahead),90)
        if None not in (q["thigh"],q["shin"],q["foot"]):
            axis=cross((0,0,-1),ahead)
            for part,degrees in (("thigh",75),("shin",-100),("foot",25)):hinge(squat,q[part],axis,degrees)
    spine=find("spine")
    if squat and spine is not None:hinge(squat,spine,cross((0,0,1),ahead),20)
    for bone,degrees in ((find("neck"),20),(find("head"),40)):
        if bone is not None:turn.append([bone,[0,0,1],degrees])
    poses=[{"name":n,"parts":p} for n,p in (("Arms up",up),("Squat",squat),("Elbow bend",bend),("Head turn",turn)) if p]
    return poses,front,[q["foot"] for q in limbs if q["foot"] is not None]

def extract(path):
    """Rest mesh, bones and weights of a rigged GLB in Blender's Z-up axes, thinned for the page."""
    doc,blob=read_glb(path);world,parent=scene_nodes(doc);nodes=doc["nodes"]
    used=[i for i in world if "mesh" in nodes[i] and "skin" in nodes[i]]
    joints=list(dict.fromkeys(j for i in used for j in doc["skins"][nodes[i]["skin"]]["joints"]))
    if not joints:raise ValueError("no skinned mesh")
    if len(joints)>255:raise ValueError("more than 255 bones")
    order={n:k for k,n in enumerate(world)};joints.sort(key=order.__getitem__)
    slot={j:k for k,j in enumerate(joints)};bones=[]
    for j in joints:
        p=parent.get(j)
        while p is not None and p not in slot:p=parent.get(p)
        bones.append({"name":str(nodes[j].get("name","Bone %d"%j)),"parent":-1 if p is None else slot[p],
                      "head":[round(x,6) for x in zup(*world[j][12:15])]})
    points,skins,tris,meshes=[],[],[],[];dropped=0.;unweighted=0
    for i in used:
        skin=doc["skins"][nodes[i]["skin"]];mesh=doc["meshes"][nodes[i]["mesh"]]
        meshes.append(str(nodes[i].get("name") or mesh.get("name","Mesh")))
        n=len(skin["joints"]);table=[slot[j] for j in skin["joints"]]
        bind=accessor(doc,blob,skin["inverseBindMatrices"])[0] if "inverseBindMatrices" in skin else array.array("f",(1.,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1)*n)
        if len(bind)<16*n:raise ValueError("missing bind matrices")
        rest=[multiply(world[j],bind[16*k:16*k+16]) for k,j in enumerate(skin["joints"])]
        still=all(abs(x-(r%5==0))<1e-5 for m in rest for r,x in enumerate(m))
        for prim in mesh["primitives"]:
            if prim.get("mode",4)!=4:continue
            at=prim["attributes"];pos,_=accessor(doc,blob,at["POSITION"]);count=len(pos)//3;base=len(points)
            if pos.typecode!="f" or base+count>MAX_SOURCE:raise ValueError("unsupported or oversized mesh")
            sets=[]
            for k in range(4):
                if f"JOINTS_{k}" not in at:break
                j,_=accessor(doc,blob,at[f"JOINTS_{k}"]);w,top=accessor(doc,blob,at[f"WEIGHTS_{k}"])
                if len(j)!=4*count or len(w)!=4*count:raise ValueError("weight count differs from vertex count")
                sets.append((j,w,top or 1))
            cache={}
            for v in range(count):
                pairs=[(j[c],w[c]/top) for j,w,top in sets for c in range(4*v,4*v+4) if w[c]>0]
                p=pos[3*v:3*v+3];total=sum(x for _,x in pairs)
                if total<=1e-8:unweighted+=1
                else:
                    if max(j for j,_ in pairs)>=n:raise ValueError("weight refers to a missing bone")
                    if len(pairs)>4:dropped=max(dropped,sum(sorted((x for _,x in pairs),reverse=True)[4:])/total)
                    if not still:
                        m=[sum(x*rest[j][r] for j,x in pairs)/total for r in range(16)]
                        p=[m[r]*p[0]+m[4+r]*p[1]+m[8+r]*p[2]+m[12+r] for r in range(3)]
                key=tuple(pairs);skinned=cache.get(key)
                if skinned is None:skinned=cache[key]=quantise([(table[j],x) for j,x in pairs])
                points.append(zup(*p));skins.append(skinned)
            index=accessor(doc,blob,prim["indices"])[0] if "indices" in prim else range(count)
            if len(index)%3 or max(index)>=count:raise ValueError("bad triangle index")
            it=iter(index);tris+=[(base+a,base+b,base+c) for a,b,c in zip(it,it,it)]
    if not tris:raise ValueError("no triangles")
    keep,out,reduced=thin(points,skins,tris);poses,front,feet=test_poses(bones)
    flat=chain.from_iterable
    return {"positions":encode("f",flat(points[i] for i in keep)),"joints":encode("B",flat(skins[i][0] for i in keep)),
        "weights":encode("B",flat(skins[i][1] for i in keep)),"triangles":encode("H",flat(out)),"bones":bones,"meshes":meshes,
        "poses":poses,"front":front,"feet":feet,"vertices":len(keep),"source_vertices":len(points),"reduced":reduced,
        "unweighted":unweighted,"dropped":round(dropped,6)}

def section(dest):
    """HTML section and script for the report. Both are plain text; any problem leaves the skeleton view alone."""
    path=Path(dest)/"character.glb"
    if not path.is_file():return "",""
    try:
        data=extract(path)
        # "<" is escaped so no model name can end the script element.
        payload=json.dumps(data,allow_nan=False,separators=(",",":")).replace("<","\\u003c")
    except Exception as exc:
        return f'<p class="muted">Skinned view unavailable: {html.escape(str(exc)[:200] or type(exc).__name__)}. The skeleton preview below still works.</p>',""
    esc=lambda s:html.escape(s,quote=True)
    notes=[f'{data["source_vertices"]:,} vertices in character.glb']
    if data["reduced"]:notes.append(f'thinned to {data["vertices"]:,} for this page')
    if data["dropped"]:notes.append(f'up to {data["dropped"]:.1%} of a vertex weight is beyond the four strongest bones and not shown')
    if data["unweighted"]:notes.append(f'{data["unweighted"]:,} unweighted vertices')
    poses="".join(f'<div class="pose"><button type="button" data-pose="{i}">{esc(p["name"])}</button><span class="muted">Amount</span>'
        f'<input type="range" id="pose{i}" aria-label="{esc(p["name"])} amount" min="0" max="100" value="0"><output for="pose{i}">0%</output></div>' for i,p in enumerate(data["poses"]))
    options='<option value="-1">Off</option>'+"".join(f'<option value="{i}">{esc(b["name"])}</option>' for i,b in enumerate(data["bones"]))
    return (STYLE+'<section id="skin"><h2>Skinned character</h2><p id="skin-off" class="muted">This view needs JavaScript and WebGL. The skeleton preview below still works.</p>'
        '<div id="skin-ui" hidden><canvas id="skin-canvas" tabindex="0" role="img" aria-label="Skinned character in the chosen pose" aria-describedby="skin-keys"></canvas>'
        f'<div><div class="skin-row"><button type="button" data-view="0">Front</button><button type="button" data-view="90">Side</button><button type="button" data-view="180">Back</button><button type="button" id="skin-rest">Rest pose</button></div>{poses}'
        f'<label for="skin-bone">Show weights of</label> <select id="skin-bone">{options}</select>'
        '<div id="skin-legend" hidden><div class="ramp"></div><div class="skin-scale"><span>above 0</span><span>0.5</span><span>1</span></div>'
        '<p class="muted">Grey: no weight from this bone. Magenta: no weight from any bone.</p></div>'
        '<p id="skin-keys" class="muted">Drag to orbit, pinch to zoom. After clicking the view: arrow keys orbit, wheel or + and - zoom, Home resets.</p>'
        f'<p class="muted">{esc("; ".join(notes))}. Meshes: {esc(", ".join(data["meshes"]))}. Poses are applied here with linear blend skinning; the squat keeps the feet in place on screen.</p></div></div></section>'
        f'<script type="application/json" id="skin-data">{payload}</script>',"<script>"+SCRIPT+"</script>")

STYLE="""<style>
[hidden]{display:none!important}#skin-ui{display:grid;grid-template-columns:minmax(0,3fr) minmax(0,2fr);gap:16px}#skin-canvas{height:520px;touch-action:pan-y;cursor:grab;display:block}
#skin button,#skin select{background:#22332c;color:var(--fg);border:1px solid var(--line);border-radius:6px;padding:8px 12px;font:inherit;max-width:100%}#skin button{cursor:pointer}
#skin :focus-visible{outline:2px solid var(--accent);outline-offset:2px}.skin-row{display:flex;flex-wrap:wrap;gap:8px;margin-bottom:12px}
.pose{display:grid;grid-template-columns:110px auto 1fr 44px;align-items:center;gap:8px;margin-bottom:8px}#skin .pose input{width:100%}
.ramp{height:12px;border-radius:4px;margin-top:10px;background:linear-gradient(90deg,#3b2a8c,#21748c,#33b37a,#fae626)}.skin-scale{display:flex;justify-content:space-between;font-size:12px}
@media(max-width:700px){#skin-ui{grid-template-columns:1fr}#skin-canvas{height:380px}}
</style>"""

SCRIPT=r"""
// maths start
function bytes(s){const b=atob(s),u=new Uint8Array(b.length);for(let i=0;i<b.length;i++)u[i]=b.charCodeAt(i);return u}
// Rotation about a world axis as three rows.
function turn(a,degrees){
 const t=degrees*Math.PI/180,s=Math.sin(t),c=Math.cos(t),k=1-c,n=Math.hypot(...a),x=a[0]/n,y=a[1]/n,z=a[2]/n;
 return [c+k*x*x,k*x*y-s*z,k*x*z+s*y,k*x*y+s*z,c+k*y*y,k*y*z-s*x,k*x*z-s*y,k*y*z+s*x,c+k*z*z];
}
function mul(a,b){const m=[];for(let r=0;r<9;r+=3)for(let c=0;c<3;c++)m.push(a[r]*b[c]+a[r+1]*b[c+3]+a[r+2]*b[c+6]);return m}
function apply(m,p){return [0,3,6].map((r,i)=>m[r]*p[0]+m[r+1]*p[1]+m[r+2]*p[2]+(m.length>9?m[9+i]:0))}
// Rest-to-posed matrix of every bone: 9 rotation values by row, then the offset. Parents come first.
function boneMatrices(bones,poses,amounts){
 const local=bones.map(()=>null),out=[];
 poses.forEach((p,i)=>{if(amounts[i])for(const [bone,axis,degrees] of p.parts){const r=turn(axis,degrees*amounts[i]);local[bone]=local[bone]?mul(r,local[bone]):r}});
 bones.forEach((b,i)=>{
  let r=local[i]||[1,0,0,0,1,0,0,0,1];const h=apply(r,b.head);let move=b.head.map((x,k)=>x-h[k]);
  if(b.parent>=0){const p=out[b.parent];move=apply(p,move);r=mul(p,r)}
  out.push([...r,...move]);
 });
 return out;
}
// Linear blend skinning. Vertices without weights stay where they are.
function skin(P,J,W,M,out){
 const m=new Float64Array(12);
 for(let v=0,n=P.length/3;v<n;v++){
  const x=P[3*v],y=P[3*v+1],z=P[3*v+2];let sum=0;m.fill(0);
  for(let k=4*v;k<4*v+4;k++){const w=W[k]/255;if(w){const b=M[J[k]];sum+=w;for(let i=0;i<12;i++)m[i]+=w*b[i]}}
  if(!sum)m[0]=m[4]=m[8]=1;
  out[3*v]=m[0]*x+m[1]*y+m[2]*z+m[9];out[3*v+1]=m[3]*x+m[4]*y+m[5]*z+m[10];out[3*v+2]=m[6]*x+m[7]*y+m[8]*z+m[11];
 }
 return out;
}
// maths end
(function(){
 const $=id=>document.getElementById(id),cv=$("skin-canvas"),d=JSON.parse($("skin-data").textContent);
 let gl=null;try{gl=cv.getContext("webgl",{antialias:true,alpha:false})}catch(e){}
 if(!gl)return;
 const P=new Float32Array(bytes(d.positions).buffer),J=bytes(d.joints),W=bytes(d.weights),T=new Uint16Array(bytes(d.triangles).buffer);
 const count=P.length/3,out=new Float32Array(P.length),normal=new Float32Array(P.length),heat=new Float32Array(count);
 const lo=[1e30,1e30,1e30],hi=[-1e30,-1e30,-1e30];for(let i=0;i<P.length;i++){lo[i%3]=Math.min(lo[i%3],P[i]);hi[i%3]=Math.max(hi[i%3],P[i])}
 const mid=lo.map((x,i)=>(x+hi[i])/2),radius=Math.max(Math.hypot(...lo.map((x,i)=>hi[i]-x))/2,1e-6);
 const amounts=d.poses.map(()=>0),inputs=d.poses.map((_,i)=>$("pose"+i)),calm=matchMedia("(prefers-reduced-motion: reduce)");
 let yaw=25,pitch=8,zoom=1,shift=[0,0,0],queued=false,posed=true,program,buffers,uniform,lost=false,motion=0;
 function setup(){
  program=gl.createProgram();
  const add=(type,text)=>{const s=gl.createShader(type);gl.shaderSource(s,text);gl.compileShader(s);gl.attachShader(program,s)};
  add(gl.VERTEX_SHADER,"attribute vec3 p,n;attribute float h;uniform vec3 mid,right,up,eye;uniform vec3 size;varying vec3 vn;varying float vh;void main(){vec3 q=p-mid;gl_Position=vec4(dot(q,right)*size.x,dot(q,up)*size.y,-dot(q,eye)*size.z,1.);vn=n;vh=h;}");
  // The ramp runs from dark to light so it also reads without colour vision.
  // "light" equals "eye" but needs its own name: a shared uniform must have one precision in both shaders.
  add(gl.FRAGMENT_SHADER,"precision mediump float;uniform vec3 light;uniform float weights;varying vec3 vn;varying float vh;vec3 ramp(float t){vec3 a=vec3(.23,.165,.55),b=vec3(.13,.455,.55),c=vec3(.2,.7,.48),e=vec3(.98,.9,.15);return t<.333?mix(a,b,t*3.):t<.667?mix(b,c,t*3.-1.):mix(c,e,t*3.-2.);}void main(){vec3 c=vec3(.62,.74,.68);if(weights>.5)c=vh<-.001?vec3(1.,.1,.9):vh<.001?vec3(.45):ramp(clamp(vh,0.,1.));float l=.35+.65*abs(dot(normalize(vn+vec3(1e-4)),light));gl_FragColor=vec4(c*l,1.);}");
  gl.linkProgram(program);if(!gl.getProgramParameter(program,gl.LINK_STATUS))return false;
  gl.useProgram(program);uniform={};for(const n of ["mid","right","up","eye","light","size","weights"])uniform[n]=gl.getUniformLocation(program,n);
  buffers=[["p",3],["n",3],["h",1]].map(([name,size])=>{const b=gl.createBuffer(),a=gl.getAttribLocation(program,name);gl.bindBuffer(gl.ARRAY_BUFFER,b);gl.enableVertexAttribArray(a);gl.vertexAttribPointer(a,size,gl.FLOAT,false,0,0);return b});
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,gl.createBuffer());gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,T,gl.STATIC_DRAW);
  gl.enable(gl.DEPTH_TEST);gl.clearColor(.067,.11,.094,1);posed=true;return true;
 }
 function upload(i,data){gl.bindBuffer(gl.ARRAY_BUFFER,buffers[i]);gl.bufferData(gl.ARRAY_BUFFER,data,gl.DYNAMIC_DRAW)}
 function repose(){
  const M=boneMatrices(d.bones,d.poses,amounts);skin(P,J,W,M,out);normal.fill(0);
  for(let i=0;i<T.length;i+=3){
   const a=3*T[i],b=3*T[i+1],c=3*T[i+2],ux=out[b]-out[a],uy=out[b+1]-out[a+1],uz=out[b+2]-out[a+2],vx=out[c]-out[a],vy=out[c+1]-out[a+1],vz=out[c+2]-out[a+2];
   const x=uy*vz-uz*vy,y=uz*vx-ux*vz,z=ux*vy-uy*vx;for(const k of [a,b,c]){normal[k]+=x;normal[k+1]+=y;normal[k+2]+=z}
  }
  for(let i=0;i<normal.length;i+=3){const l=Math.hypot(normal[i],normal[i+1],normal[i+2])||1;normal[i]/=l;normal[i+1]/=l;normal[i+2]/=l}
  shift=[0,0,0];for(const f of d.feet){const h=d.bones[f].head,q=apply(M[f],h);for(let k=0;k<3;k++)shift[k]+=(q[k]-h[k])/d.feet.length}
  upload(0,out);upload(1,normal);
 }
 function weigh(){
  const bone=Number($("skin-bone").value);
  for(let v=0;v<count;v++){let s=0,all=0;for(let k=4*v;k<4*v+4;k++){all+=W[k];if(J[k]===bone)s+=W[k]}heat[v]=all?s/255:-1}
  upload(2,heat);$("skin-legend").hidden=bone<0;
 }
 function draw(){
  queued=false;if(lost)return;
  const q=Math.min(devicePixelRatio||1,2),w=Math.max(1,Math.round(cv.clientWidth*q)),h=Math.max(1,Math.round(cv.clientHeight*q));
  if(cv.width!==w||cv.height!==h){cv.width=w;cv.height=h}
  if(posed){repose();weigh();posed=false}
  gl.viewport(0,0,w,h);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
  const a=(d.front*90+yaw)*Math.PI/180,b=pitch*Math.PI/180,s=zoom/(1.05*radius)*Math.min(1,w/h),R=[-Math.sin(a),Math.cos(a),0];
  const E=[Math.cos(b)*Math.cos(a),Math.cos(b)*Math.sin(a),Math.sin(b)],U=[-Math.sin(b)*Math.cos(a),-Math.sin(b)*Math.sin(a),Math.cos(b)];
  gl.uniform3fv(uniform.mid,mid.map((x,i)=>x+shift[i]));gl.uniform3fv(uniform.right,R);gl.uniform3fv(uniform.up,U);gl.uniform3fv(uniform.eye,E);gl.uniform3fv(uniform.light,E);
  gl.uniform3f(uniform.size,s*h/w,s,1/(4*radius));gl.uniform1f(uniform.weights,Number($("skin-bone").value)>=0?1:0);
  gl.drawElements(gl.TRIANGLES,T.length,gl.UNSIGNED_SHORT,0);
 }
 function ask(){if(!queued){queued=true;requestAnimationFrame(draw)}}
 function show(){inputs.forEach((e,i)=>{e.value=Math.round(amounts[i]*100);e.nextElementSibling.textContent=e.value+"%"});posed=true;ask()}
 function go(target){
  const id=++motion,from=amounts.slice(),start=performance.now();
  if(calm.matches){target.forEach((x,i)=>amounts[i]=x);show();return}
  (function step(){if(id!==motion)return;const t=Math.min(1,(performance.now()-start)/350),e=t*t*(3-2*t);target.forEach((x,i)=>amounts[i]=from[i]+(x-from[i])*e);show();if(t<1)requestAnimationFrame(step)})();
 }
 function orbit(dx,dy){yaw-=dx;pitch=Math.max(-89,Math.min(89,pitch+dy));ask()}
 function scale(f){zoom=Math.max(.4,Math.min(12,zoom*f));ask()}
 if(!setup())return;
 $("skin-off").hidden=true;$("skin-ui").hidden=false;
 inputs.forEach((e,i)=>e.addEventListener("input",()=>{motion++;amounts[i]=e.value/100;show()}));
 document.querySelectorAll("#skin [data-pose]").forEach(b=>b.addEventListener("click",()=>go(amounts.map((_,i)=>i===Number(b.dataset.pose)?1:0))));
 document.querySelectorAll("#skin [data-view]").forEach(b=>b.addEventListener("click",()=>{yaw=Number(b.dataset.view);pitch=0;ask()}));
 $("skin-rest").addEventListener("click",()=>go(amounts.map(()=>0)));
 $("skin-bone").addEventListener("change",()=>{posed=true;ask()});
 const held=new Map(),gap=()=>{const [a,b]=[...held.values()];return Math.hypot(a[0]-b[0],a[1]-b[1])||1};
 cv.addEventListener("pointerdown",e=>{held.set(e.pointerId,[e.clientX,e.clientY]);cv.setPointerCapture(e.pointerId)});
 cv.addEventListener("pointermove",e=>{
  const old=held.get(e.pointerId);if(!old)return;const before=held.size===2?gap():0;held.set(e.pointerId,[e.clientX,e.clientY]);
  if(held.size===1)orbit((e.clientX-old[0])*360/cv.clientHeight,(e.clientY-old[1])*360/cv.clientHeight);else if(before)scale(gap()/before);
 });
 for(const n of ["pointerup","pointercancel","lostpointercapture"])cv.addEventListener(n,e=>held.delete(e.pointerId));
 // The wheel scrolls the page unless the view has focus.
 cv.addEventListener("wheel",e=>{if(document.activeElement!==cv&&!e.ctrlKey)return;e.preventDefault();scale(Math.pow(.95,e.deltaY*(e.deltaMode?16:1)*.02))},{passive:false});
 cv.addEventListener("keydown",e=>{
  if(e.ctrlKey||e.metaKey||e.altKey)return;
  const f={ArrowLeft:()=>orbit(-10,0),ArrowRight:()=>orbit(10,0),ArrowUp:()=>orbit(0,-10),ArrowDown:()=>orbit(0,10),"+":()=>scale(1.15),"=":()=>scale(1.15),"-":()=>scale(1/1.15),Home:()=>{yaw=25;pitch=8;zoom=1;ask()}}[e.key];
  if(f){e.preventDefault();f()}
 });
 cv.addEventListener("webglcontextlost",e=>{e.preventDefault();lost=true});
 cv.addEventListener("webglcontextrestored",()=>{lost=!setup();ask()});
 if(window.ResizeObserver)new ResizeObserver(ask).observe(cv);else addEventListener("resize",ask);
 ask();
})();
"""
