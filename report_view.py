"""Create a local, self-contained job report using only the standard library."""
import json, html
from pathlib import Path

def write_report(dest,data):
    def esc(s):return html.escape(str(s),quote=True)
    def num(v):return f"{v:.4f}" if isinstance(v,(float,int)) else esc(v)
    status=data.get("status","FAIL")
    fit=data.get("fit",{})
    hand=fit.get("hands",{}).get("status",fit.get("hand_detail","Source" if "source_frames" in data else "—"))
    orientation=data.get("orientation",{})
    audit=data.get("overlap_audit",{})
    candidates=data.get("candidates",{})
    poses=data.get("final_pose_tests",[])
    exports=data.get("export_verification",[])
    controls=data.get("control_validation",{})
    marker_count=data.get("marker_mode",{}).get("provided_count",0)
    rows=[]
    for name,c in candidates.items():
        rows.append(f'<tr><td>{esc(name)}</td><td>{num(c.get("score","—"))}</td><td class="{("pass" if c.get("passed") else "fail")}">{("PASS" if c.get("passed") else "FAIL")}</td></tr>')
    def table(headers,body):
        return '<table><thead><tr>'+''.join(f'<th>{esc(h)}</th>' for h in headers)+'</tr></thead><tbody>'+''.join(body)+'</tbody></table>'
    p_rows=[]
    for p in poses:
        p_rows.append("<tr>"+''.join(f"<td>{esc(p.get(k,'—')) if k in ('pose','mesh') else num(p.get(k,'—'))}</td>" for k in ("pose","mesh","p99_stretch","p01_compress","max_stretch","collapsed_fraction"))+f'<td class="{("pass" if p.get("passed") else "fail")}">{("PASS" if p.get("passed") else "FAIL")}</td></tr>')
    exp_rows=[]
    for f in exports:
        exp_rows.append("<tr>"+''.join(f"<td>{esc(f.get(k,'—')) if k in ('format','status') else num(f.get(k,'—'))}</td>" for k in ("format","bones","control_bones","weighted_vertices","sampled_fidelity_vertices","max_bone_head_deviation","max_sample_weight_l1_deviation","status"))+"</tr>")
    weights=[]
    for name,checks in data.get("weight_checks",{}).items():
        weights.append("<tr><td>"+esc(name)+"</td>"+''.join(f"<td>{esc(checks.get(k,'—'))}</td>" for k in ("unweighted","bad_sums","outside_local_mask","excess_influences","negative","nonfinite"))+"</tr>")
    overlap_rows=[]
    for p in audit.get("poses",[]):
        flagged=p.get("flagged",{})
        overlap_rows.append(f'<tr><td>{esc(p["pose"])}</td><td>{sum(p.get("new_overlap_pairs",{}).values())}</td><td>{esc(", ".join(f"{k}: {v}" for k,v in flagged.items()) or "—")}</td></tr>')
    control_rows=[]
    for q in controls.get("tests",[]):
        error=q.get("reach_error",q.get("max_error",q.get("foot_target_error",q.get("rotation_error_degrees",q.get("inactive_target_delta","—")))))
        control_rows.append(f'<tr><td>{esc(q["name"])}</td><td>{num(error)}</td><td class="{("pass" if q["passed"] else "fail")}">{("PASS" if q["passed"] else "FAIL")}</td></tr>')
    skeleton=json.dumps(data.get("skeleton",[]),allow_nan=False).replace("<","\\u003c")
    warnings=[data.get("error")] if data.get("error") else []
    warnings+=data.get("warnings",[])
    notes=''.join(f'<p class="warning">{esc(x)}</p>' for x in warnings)
    section=""
    detail=data.get("refinement",{})
    if detail:
        prior=candidates[detail["base"]]["poses"]
        tested=candidates[detail["candidate"]]["poses"]
        decision=(f"Applied updated weights to {detail['changed']:,} vertices." if detail["accepted"]
                  else "Kept the original weights. The trial did not meet all improvement targets.")
        changes=[]
        for before,after in zip(prior,tested):
            values=[esc(before["pose"]),num(before["max_stretch"]),num(after["max_stretch"]),
                    num(before["p99_stretch"]),num(after["p99_stretch"])]
            changes.append("<tr>"+"".join(f"<td>{x}</td>" for x in values)+"</tr>")
        section=("<section><h2>Automatic weight refinement</h2><p>"+decision+
                 "</p><p>Edge length relative to rest. A value of 1 means unchanged length. P99 covers 99% of edges.</p>"+
                 table(["Pose","Original peak","Trial peak","Original P99","Trial P99"],changes)+"</section>")
    try:
        from report_mesh import section as skinned
        skin,skin_script=skinned(dest)
    except Exception:skin=skin_script=""
    content=f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>VaultLabz AutoRig job report</title>
<style>
:root{{--bg:#101715;--panel:#18231f;--line:#34443c;--fg:#e3ebe7;--muted:#a4b8ae;--accent:#7ae5a7}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);font:14px/1.5 system-ui,sans-serif;color:var(--fg)}}main{{max-width:1200px;margin:auto;padding:28px}}h1{{font-size:28px;margin:0 0 4px}}h2{{font-size:17px;margin:0 0 12px;color:var(--accent)}}.muted{{color:var(--muted)}}.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin:22px 0}}.card,section{{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:16px}}.card b{{display:block;font-size:25px}}.pass{{color:#7ae5a7}}.fail,.warning{{color:#ffb6a7}}section{{margin-bottom:14px;overflow:auto}}.split{{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:14px}}table{{border-collapse:collapse;width:100%;font-size:12px}}td,th{{padding:10px;text-align:left;border-bottom:1px solid var(--line)}}th{{color:var(--muted)}}canvas{{width:100%;height:390px;background:#111c18;border-radius:8px}}input[type=range]{{width:80%;accent-color:var(--accent)}}a{{color:var(--accent)}}@media(max-width:700px){{.split{{grid-template-columns:1fr}}main{{padding:16px}}}}
</style><main><h1>VAULTLABZ / AUTORIG</h1><div class="muted">{esc(Path(data.get("input","Job")).name)} · Local validation report</div>{notes}
<div class="cards"><div class="card"><span class="muted">Job status</span><b class="{("pass" if status=="PASS" else "fail")}">{esc(status)}</b></div><div class="card"><span class="muted">Deform bones</span><b>{esc(fit.get("bone_count","—"))}</b></div><div class="card"><span class="muted">Control bones</span><b>{esc(controls.get("controls",0))}</b></div><div class="card"><span class="muted">Hands</span><b style="font-size:18px">{esc(hand)}</b></div><div class="card"><span class="muted">Overlap audit</span><b style="font-size:18px">{esc(audit.get("status","—"))}</b></div></div>
{skin}
<div class="split"><section><h2>Fitted skeletal preview</h2><canvas id="skel" width="640" height="460"></canvas><label>Orbit <input type="range" id="angle" min="-180" max="180" value="0"></label><div class="muted" id="hover">Actual fitted joint coordinates; mesh surface is not displayed.</div></section>
<section><h2>Solver candidates</h2><p>Selected: <b>{esc(data.get("selected_method","—"))}</b></p><p>Axis normalization: {esc(orientation.get("rotated","—"))} · Time: {num(data.get("seconds","—"))} s</p><p>Manual joint hotspots: {esc(marker_count)}</p>{table(["Method","Score","Status"],rows)}</section></div>
{section}<section><h2>Weight validation</h2>{table(["Mesh","Unweighted","Bad sums","Outside mask","Over limit","Negative","Nonfinite"],weights)}</section>
<section><h2>Animation control tests</h2><p>Passed: {esc(controls.get("passed_tests","—"))} / {esc(controls.get("test_count","—"))}; bind-pose vertex displacement: {num(controls.get("rest",{}).get("mesh_max_delta","—"))}</p>{table(["Test","Measured error (model units or degrees)","Status"],control_rows)}</section>
<section><h2>Export verification</h2>{table(["Format","Deform bones","Controls","Weighted vertices","Samples","Head delta","Weight L1 delta","Status"],exp_rows)}</section>
<section><h2>Pose stress tests</h2>{table(["Pose","Mesh","P99 stretch","P01 compression","Peak stretch","Collapsed share","Status"],p_rows)}</section>
<section><h2>Cross-region overlap audit</h2><p class="muted">Baseline-relative body-region overlap counts. This does not certify all collisions or clothing interactions.</p>{table(["Pose","New overlaps","Flagged region pairs"],overlap_rows)}</section>
<p class="muted">PASS indicates configured checks passed, not a guarantee of visual or anatomical accuracy. Open the JSON report for all recorded metrics.</p><p><a href="report.json">Raw JSON</a> · <a href="blender.log">Blender log</a></p></main>
<script>
const bones={skeleton};const canvas=document.getElementById("skel"),ctx=canvas.getContext("2d"),slider=document.getElementById("angle"),hover=document.getElementById("hover");
let projected=[];
function draw(){{
 ctx.clearRect(0,0,canvas.width,canvas.height);projected=[];
 if(!bones.length){{ctx.fillStyle="#a4b8ae";ctx.fillText("See source skeleton in Blender",30,30);return;}}
 const pts=bones.flatMap(b=>[b.head,b.tail]),theta=Number(slider.value)*Math.PI/180;
 const transform=p=>[p[0]*Math.cos(theta)-p[1]*Math.sin(theta),p[2]];
 const pp=pts.map(transform),xs=pp.map(p=>p[0]),zs=pp.map(p=>p[1]);
 const minX=Math.min(...xs),maxX=Math.max(...xs),minZ=Math.min(...zs),maxZ=Math.max(...zs);
 const scale=Math.min((canvas.width-65)/Math.max(maxX-minX,1e-8),(canvas.height-40)/Math.max(maxZ-minZ,1e-8));
 const proj=p=>{{const q=transform(p);return [canvas.width/2+(q[0]-(minX+maxX)/2)*scale,canvas.height/2-(q[1]-(minZ+maxZ)/2)*scale]}};
 for(const b of bones){{const a=proj(b.head),z=proj(b.tail);projected.push({{a,z,name:b.name}});ctx.strokeStyle=b.region.includes(".L")?"#70e5a5":b.region.includes(".R")?"#79a8e6":"#dedf9b";ctx.lineWidth=b.region.startsWith("digit")?2:4;ctx.beginPath();ctx.moveTo(...a);ctx.lineTo(...z);ctx.stroke();ctx.fillStyle=ctx.strokeStyle;for(const p of [a,z]){{ctx.beginPath();ctx.arc(p[0],p[1],b.region.startsWith("digit")?2.5:4,0,2*Math.PI);ctx.fill()}}}}
}}
slider.addEventListener("input",draw);canvas.addEventListener("mousemove",e=>{{const r=canvas.getBoundingClientRect(),p=[(e.clientX-r.left)*canvas.width/r.width,(e.clientY-r.top)*canvas.height/r.height];let hit=null,minimum=12;for(const b of projected){{const dx=b.z[0]-b.a[0],dy=b.z[1]-b.a[1],f=Math.max(0,Math.min(1,((p[0]-b.a[0])*dx+(p[1]-b.a[1])*dy)/Math.max(dx*dx+dy*dy,1e-9)));const d=Math.hypot(p[0]-b.a[0]-dx*f,p[1]-b.a[1]-dy*f);if(d<minimum){{minimum=d;hit=b}}}}hover.textContent=hit?hit.name:"Actual fitted joint coordinates; mesh surface is not displayed."}});draw();
</script>{skin_script}</html>"""
    path=Path(dest)/"report.html";path.write_text(content,encoding="utf-8");return path
