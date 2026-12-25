"""Native desktop UI; no pip dependencies."""
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path
import threading, queue, os, sys, subprocess
from autorig import ROOT, find_blender, model_files, refused, run_job
from engine.formats import PATTERN

BG="#101715"; PANEL="#18231f"; LINE="#31443c"; FG="#e3ebe7"; MUTED="#a0b6ab"; ACCENT="#7ae5a7"
class App(tk.Tk):
    def __init__(self):
        super().__init__(); self.title("VaultLabz AutoRig Engine 0.7.0"); self.geometry("1160x850");self.minsize(900,720);self.configure(bg=BG)
        self.files=[];self.events=queue.Queue();self.proc=None;self.cancel=threading.Event();self.busy=False;self.last=None
        self.blender=tk.StringVar(value=find_blender()); self.output=tk.StringVar(value=str(ROOT/"output"))
        self.formats={key:tk.BooleanVar(value=True) for key in ("blend","fbx","glb")}
        self.method=tk.StringVar(value="auto");self.validation=tk.StringVar(value="strict"); self.threads=tk.IntVar(value=0);self.hands=tk.StringVar(value="auto");self.orientation=tk.StringVar(value="auto");self.collision=tk.StringVar(value="strict");self.rig=tk.StringVar(value="controls");self.marker_path=None;self.marker_status=tk.StringVar(value="Automatic joint placement (no marker file)")
        self.status=tk.StringVar(value="Awaiting input");self.count=tk.StringVar(value="0 models")
        self.style=ttk.Style(self);self.style.theme_use("clam")
        self.style.configure(".",background=PANEL,foreground=FG,fieldbackground=BG,bordercolor=LINE,font=("Segoe UI",10))
        self.style.configure("TButton",padding=7);self.style.map("TButton",background=[("active",LINE)])
        self.style.configure("Run.TButton",background=ACCENT,foreground=BG,font=("Segoe UI",11,"bold"),padding=10)
        self.style.map("Run.TButton",background=[("active","#a9f3c7"),("disabled",LINE)])
        self.style.configure("Horizontal.TProgressbar",background=ACCENT,troughcolor=BG,bordercolor=LINE)
        self.build();self.after(100,self.poll);self.protocol("WM_DELETE_WINDOW",self.close)
    def label(self,parent,text,**kw):
        return tk.Label(parent,text=text,bg=kw.pop("bg",PANEL),fg=kw.pop("fg",FG),font=kw.pop("font",("Segoe UI",10)),**kw)
    def build(self):
        header=tk.Frame(self,bg=BG);header.pack(fill="x",padx=24,pady=(18,13))
        self.label(header,"VAULTLABZ / AUTORIG",bg=BG,fg=ACCENT,font=("Segoe UI",19,"bold")).pack(anchor="w")
        self.label(header,"Local humanoid rigging • Bone fitting / Weight solving / Pose validation",bg=BG,fg=MUTED).pack(anchor="w")
        main=tk.Frame(self,bg=BG);main.pack(fill="both",expand=True,padx=24,pady=(0,12))
        left=tk.Frame(main,bg=PANEL,padx=14,pady=14,width=345);left.pack(side="left",fill="y",padx=(0,12));left.pack_propagate(False)
        right=tk.Frame(main,bg=PANEL,padx=14,pady=14);right.pack(side="left",fill="both",expand=True)
        self.label(left,"INPUT QUEUE",fg=ACCENT,font=("Segoe UI",11,"bold")).pack(anchor="w")
        self.list=tk.Listbox(left,height=5,bg=BG,fg=FG,selectbackground=LINE,borderwidth=0,highlightthickness=1,highlightbackground=LINE)
        self.list.pack(fill="x",pady=8)
        r=tk.Frame(left,bg=PANEL);r.pack(fill="x")
        for text,fn in [("Add files",self.add_files),("Folder",self.add_folder),("Clear",self.clear)]:
            ttk.Button(r,text=text,command=fn).pack(side="left",padx=(0,4),expand=True,fill="x")
        self.label(left,"BLENDER EXECUTABLE",fg=MUTED).pack(anchor="w",pady=(12,4))
        self.path_row(left,self.blender,self.pick_blender)
        self.label(left,"OUTPUT DIRECTORY",fg=MUTED).pack(anchor="w",pady=(10,4))
        self.path_row(left,self.output,self.pick_output)
        self.label(left,"SKINNING METHOD",fg=MUTED).pack(anchor="w",pady=(10,4))
        ttk.Combobox(left,state="readonly",textvariable=self.method,values=("auto","geometry","heat")).pack(fill="x")
        self.label(left,"VALIDATION PROFILE",fg=MUTED).pack(anchor="w",pady=(10,4))
        ttk.Combobox(left,state="readonly",textvariable=self.validation,values=("strict","relaxed")).pack(fill="x")
        self.label(left,"HAND DETAIL",fg=MUTED).pack(anchor="w",pady=(10,4))
        ttk.Combobox(left,state="readonly",textvariable=self.hands,values=("auto","required","body")).pack(fill="x")
        self.label(left,"AXIS / OVERLAP AUDIT",fg=MUTED).pack(anchor="w",pady=(10,4))
        r=tk.Frame(left,bg=PANEL);r.pack(fill="x")
        ttk.Combobox(r,state="readonly",textvariable=self.orientation,values=("auto","preserve"),width=11).pack(side="left",fill="x",expand=True,padx=(0,4))
        ttk.Combobox(r,state="readonly",textvariable=self.collision,values=("report","strict","off"),width=11).pack(side="left",fill="x",expand=True)
        self.label(left,"RIG OUTPUT",fg=MUTED).pack(anchor="w",pady=(10,4))
        ttk.Combobox(left,state="readonly",textvariable=self.rig,values=("controls","deform")).pack(fill="x")
        self.label(left,"EXPORT FORMATS",fg=MUTED).pack(anchor="w",pady=(10,4))
        rr=tk.Frame(left,bg=PANEL);rr.pack(fill="x")
        for name,var in self.formats.items():ttk.Checkbutton(rr,text=name.upper(),variable=var).pack(side="left",padx=(0,8))
        self.label(right,"PROCESS MONITOR",fg=ACCENT,font=("Segoe UI",11,"bold")).pack(anchor="w")
        self.label(right,"Body / fingers / native IK controls • Blender 4.x • Offline",fg=MUTED).pack(anchor="w",pady=(5,10))
        marker_panel=tk.Frame(right,bg=BG,padx=12,pady=10);marker_panel.pack(fill="x",pady=(0,10))
        self.label(marker_panel,"JOINT HOTSPOTS",bg=BG,fg=ACCENT,font=("Segoe UI",11,"bold")).pack(anchor="w")
        tk.Label(marker_panel,textvariable=self.marker_status,bg=BG,fg=MUTED,wraplength=490,justify="left").pack(anchor="w")
        row=tk.Frame(marker_panel,bg=BG);row.pack(fill="x",pady=(6,0))
        ttk.Button(row,text="Open 3D marker editor",command=self.edit_markers).pack(side="left",padx=(0,5))
        ttk.Button(row,text="Load marker file",command=self.load_marker).pack(side="left",padx=(0,5))
        ttk.Button(row,text="Auto mode",command=self.clear_marker).pack(side="left")
        metrics=tk.Frame(right,bg=BG,padx=12,pady=12);metrics.pack(fill="x")
        self.label(metrics,"QUEUE",bg=BG,fg=MUTED).pack(anchor="w")
        tk.Label(metrics,textvariable=self.count,fg=FG,bg=BG,font=("Segoe UI",16,"bold")).pack(anchor="w")
        tk.Label(metrics,textvariable=self.status,fg=ACCENT,bg=BG,wraplength=480,justify="left").pack(anchor="w")
        self.progress=ttk.Progressbar(right,mode="determinate");self.progress.pack(fill="x",pady=10)
        self.log=tk.Text(right,bg=BG,fg=FG,insertbackground=FG,font=("Consolas",10),wrap="word",borderwidth=0,highlightthickness=1,highlightbackground=LINE,state="disabled")
        self.log.pack(fill="both",expand=True)
        self.write("Ready. Import a humanoid mesh or a skinned character. Existing skeletons and animations are preserved in Auto mode.\nStrict mode rejects a rig if any measured pose exceeds the configured limits.\nHand detail detects five separate digits per side when geometry permits. Native control rigs add arm/leg IK, poles and FK switches. Optional 3D joint markers override estimates. Overlap audit is limited to cross-region body surfaces.\n")
        foot=tk.Frame(self,bg=BG);foot.pack(fill="x",padx=24,pady=(0,16))
        self.start=ttk.Button(foot,text="Start automatic rigging",style="Run.TButton",command=self.run);self.start.pack(side="left",fill="x",expand=True,padx=(0,8))
        self.stop=ttk.Button(foot,text="Cancel",state="disabled",command=self.stop_job);self.stop.pack(side="left",padx=4)
        ttk.Button(foot,text="Open last job",command=self.open_last).pack(side="right")
        ttk.Button(foot,text="View report",command=self.open_report).pack(side="right",padx=4)
        ttk.Button(foot,text="Animate last rig",command=self.animate_last).pack(side="right",padx=4)
    def path_row(self,p,var,fn):
        r=tk.Frame(p,bg=PANEL);r.pack(fill="x")
        ttk.Entry(r,textvariable=var).pack(side="left",fill="x",expand=True)
        ttk.Button(r,text="…",width=3,command=fn).pack(side="right",padx=(4,0))
    def write(self,s):
        self.log.configure(state="normal");self.log.insert("end",s+"\n");self.log.see("end");self.log.configure(state="disabled")
    def add(self,paths):
        if self.busy:return
        for p in model_files(paths):
            if p not in self.files:self.files.append(p);self.list.insert("end",p.name)
        self.count.set(f"{len(self.files)} models")
        skipped=refused(paths)
        if skipped:self.status.set(skipped[0])
    def add_files(self): self.add(filedialog.askopenfilenames(filetypes=[("3D models",PATTERN)]))
    def add_folder(self):
        f=filedialog.askdirectory()
        if f:self.add([f])
    def clear(self):
        if not self.busy:self.files.clear();self.list.delete(0,"end");self.count.set("0 models");self.clear_marker()
    def clear_marker(self):
        if self.busy:return
        self.marker_path=None;self.marker_status.set("Automatic joint placement (no marker file)")
    def load_marker(self):
        if self.busy:return
        path=filedialog.askopenfilename(filetypes=[("Landmark JSON","*.json")])
        if path:self.marker_path=Path(path).resolve();self.marker_status.set("Marker-assisted: "+self.marker_path.name)
    def edit_markers(self):
        if self.busy:return
        if len(self.files)!=1 or not Path(self.blender.get()).is_file():
            messagebox.showerror("Marker editor","Choose Blender and exactly one input model.");return
        source=self.files[0]
        path=filedialog.asksaveasfilename(defaultextension=".json",initialfile=source.stem+".vlz-markers.json",filetypes=[("Landmark JSON","*.json")])
        if not path:return
        self.marker_path=Path(path).resolve()
        try:
            subprocess.Popen([self.blender.get(),"--factory-startup","--disable-autoexec","--python",str(ROOT/"engine"/"marker_editor.py"),"--","--input",str(source),"--output",str(self.marker_path)])
            self.marker_status.set("Marker editor opened. Save landmarks, then return here.")
            self.write("Marker editor launched. Open the VaultLabz sidebar in Blender, place or move joint hotspots, then click Save landmarks.")
        except OSError as ex:
            self.clear_marker();messagebox.showerror("Marker editor",str(ex))
    def pick_blender(self):
        f=filedialog.askopenfilename()
        if f:self.blender.set(f)
    def pick_output(self):
        f=filedialog.askdirectory()
        if f:self.output.set(f)
    def open_last(self):
        p=self.last or self.output.get()
        if not Path(p).exists():messagebox.showinfo("Output","No job folder yet.");return
        if sys.platform=="win32":os.startfile(str(p))
        elif sys.platform=="darwin":subprocess.Popen(["open",str(p)])
        else:subprocess.Popen(["xdg-open",str(p)])
    def animate_last(self):
        if not self.last or not (self.last/"character.blend").is_file():
            messagebox.showinfo("Animation","No completed Blender rig available.");return
        try:subprocess.Popen([self.blender.get(),"--disable-autoexec",str(self.last/"character.blend"),"--python",str(ROOT/"engine"/"rig_tools.py")])
        except OSError as ex:messagebox.showerror("Animation",str(ex))
    def open_report(self):
        import webbrowser
        if self.last and (self.last/"report.html").is_file():webbrowser.open((self.last/"report.html").resolve().as_uri())
        else:messagebox.showinfo("Report","No completed report yet.")
    def run(self):
        if self.busy:return
        blender=self.blender.get(); formats=[k for k,v in self.formats.items() if v.get()]
        if not Path(blender).is_file() or not self.files or not formats:
            messagebox.showerror("Missing input","Choose Blender, at least one input mesh and an output format.");return
        if self.marker_path and (len(self.files)!=1 or not self.marker_path.is_file()):
            messagebox.showerror("Marker file","Save the marker JSON in Blender first, or choose Auto mode. Marker-assisted jobs use one model.");return
        if self.rig.get()=="controls" and "blend" not in formats:
            messagebox.showerror("Native controls","Include BLEND to retain IK/FK controls, or choose deform-only output.");return
        try:
            out=Path(self.output.get()).expanduser().resolve();out.mkdir(parents=True,exist_ok=True)
        except OSError as e:messagebox.showerror("Output error",str(e));return
        snapshots=list(self.files);method=self.method.get();validation=self.validation.get();threads=self.threads.get();hands=self.hands.get();orientation=self.orientation.get();collision=self.collision.get();markers=self.marker_path;rig=self.rig.get()
        self.busy=True;self.cancel.clear();self.start.configure(state="disabled");self.stop.configure(state="normal")
        self.progress.configure(maximum=len(snapshots),value=0);self.status.set("Processing")
        def on_process(p):
            self.proc=p
            if p and self.cancel.is_set():p.terminate()
        def worker():
            passed=failed=0
            try:
                for i,p in enumerate(snapshots):
                    if self.cancel.is_set():break
                    self.events.put(("status",f"{i+1}/{len(snapshots)} • {p.name}"))
                    try:
                        dest,report=run_job(blender,p,out,formats,method,validation,threads,
                            lambda s:self.events.put(("log",s)),on_process,hands=hands,orientation=orientation,collision=collision,markers=markers,rig=rig)
                        self.events.put(("last",dest))
                        passed+=report["status"]=="PASS";failed+=report["status"]!="PASS"
                    except Exception as e: self.events.put(("log",str(e)));failed+=1
                    self.events.put(("progress",i+1))
            finally:self.events.put(("done",f"{passed} accepted / {failed} rejected"+(" / cancelled" if self.cancel.is_set() else "")))
        threading.Thread(target=worker,daemon=True).start()
    def stop_job(self):
        self.cancel.set();self.status.set("Cancelling")
        if self.proc and self.proc.poll() is None:
            try:self.proc.terminate()
            except OSError:pass
    def poll(self):
        try:
            while True:
                kind,value=self.events.get_nowait()
                if kind=="log":self.write(value)
                elif kind=="status":self.status.set(value)
                elif kind=="progress":self.progress["value"]=value
                elif kind=="last":self.last=value
                elif kind=="done":self.busy=False;self.status.set(value);self.start.configure(state="normal");self.stop.configure(state="disabled")
        except queue.Empty:pass
        self.after(100,self.poll)
    def close(self):
        if self.busy:
            self.stop_job()
            self.after(150,self.close)
        else:self.destroy()

def launch():
    app=App()
    if len(sys.argv)>=3:
        app.blender.set(sys.argv[1]);app.output.set(sys.argv[2]);app.add(sys.argv[3:])
    app.mainloop()
if __name__=="__main__":launch()
