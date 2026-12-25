"""Simple front end. Blender runs independently, and only Tk's thread draws."""
from pathlib import Path
from dataclasses import dataclass
import json, os, queue, subprocess, sys, tempfile, threading, time, webbrowser, zipfile
import tkinter as tk
from tkinter import filedialog, ttk, messagebox
from autorig import ROOT, find_blender, model_files, refused, run_job
from engine.formats import LABELS, PATTERN

PREFS=ROOT/'preferences.json'
BG='#10171e'
CARD='#19232d'
LINE='#2b3b49'
TEXT='#edf4fa'
MUTED='#a5bac9'
GREEN='#73e2bc'
GOLD='#ffcb82'
FONT='Segoe UI' if sys.platform=='win32' else 'DejaVu Sans'
FORMATS=('blend','fbx','glb')

@dataclass
class Item:
    path:Path
    state:str='Queued'
    detail:str=''
    folder:Path|None=None
    exports:tuple=()
    note:str=''

def guidance(reason):
    low=reason.lower()
    if reason.startswith("Check ") and " during " in reason:return reason
    for terms,tip in [
        (('orientation','containment','external bone','upright','arm not extended'),'Try an upright A or T pose, or place joints in Advanced.'),
        (('skin','deformation','overlap','control validation'),'Separate touching limbs and check joint placement in Advanced.'),
        (('digit','finger'),'Choose Body in Advanced for a single bone per hand.'),
        (('animation changed','duration changed'),'Keep the original clip. Retry with BLEND only.'),
        (('unbound','no skinned'),'Check that the mesh is bound to a single skeleton.'),
        (('blender exited','permission denied'),'Check Blender and folder permissions. See the job log for details.'),
        (('time limit',),'Blender took too long. Try fewer vertices, or --timeout on the command line.'),
        (('vertex limit',),'Reduce the mesh to fewer than 300,000 vertices.'),
        (('no space',),'Free up disk space or choose a different output folder.')]:
        if any(key in low for key in terms):return tip
    return reason[:98] or 'Check the model and retry.'

def package(items,target):
    """Write to a sibling temporary file so cancellation cannot spoil an old ZIP."""
    target=Path(target)
    with tempfile.NamedTemporaryFile(dir=target.parent,delete=False) as f:tmp=Path(f.name)
    try:
        with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
            for number,item in enumerate(items,1):
                prefix=f'{number:02d}-{item.path.stem}/' if len(items)>1 else ''
                for name in item.exports:
                    z.write(item.folder/name,prefix+item.path.stem+Path(name).suffix)
        with zipfile.ZipFile(tmp) as z:
            if z.testzip():raise ValueError('ZIP verification failed')
        tmp.replace(target)
    finally:tmp.unlink(missing_ok=True)

def prefs():
    try:
        d=json.loads(PREFS.read_text(encoding='utf-8'))
        return d if isinstance(d,dict) else {}
    except (ValueError,OSError):return {}

class Quick(tk.Tk):
    def __init__(self,inputs=()):
        super().__init__()
        self.title('VaultLabz AutoRig  ·  0.7.0')
        self.geometry('920x636');self.minsize(800,560);self.configure(bg=BG)
        self.rows={};self.events=queue.Queue();self.stop=threading.Event()
        self.busy=False;self.closing=False;self.proc=None;self.packing=False
        conf=prefs()
        self.blender=find_blender()
        self.out=Path(conf['folder']) if isinstance(conf.get('folder'),str) and conf['folder'] else ROOT/'output'
        if not isinstance(conf.get('formats'),list):conf['formats']=FORMATS
        self.formats={f:tk.BooleanVar(value=f in conf.get('formats',FORMATS)) for f in FORMATS}
        self.build()
        self.add(inputs)
        self.protocol('WM_DELETE_WINDOW',self.close)
        self.bind('<Control-o>',lambda e:self.pick())
        self.bind('<Delete>',lambda e:self.remove())
        self.timer=self.after(80,self.poll)

    def button(self,parent,text,fn,primary=False):
        return tk.Button(parent,text=text,command=fn,bg=GREEN if primary else LINE,
            fg=BG if primary else TEXT,activebackground='#97f3d5' if primary else '#405667',
            activeforeground=BG if primary else TEXT,disabledforeground='#70818e',
            bd=0,relief='flat',highlightthickness=0,cursor='hand2',padx=13,pady=8,
            font=(FONT,10,'bold' if primary else 'normal'))

    def label(self,parent,text='',size=10,color=TEXT,bold=False):
        return tk.Label(parent,text=text,font=(FONT,size,'bold' if bold else 'normal'),
            anchor='w',fg=color,bg=parent['bg'],bd=0)

    def bar(self,parent,bg=BG,**kw):
        f=tk.Frame(parent,bg=bg);f.pack(fill='x',**kw);return f

    def build(self):
        s=ttk.Style(self);s.theme_use('clam')
        s.configure('Treeview',background=CARD,fieldbackground=CARD,foreground=TEXT,
            borderwidth=0,rowheight=38,font=(FONT,10))
        s.map('Treeview',background=[('selected','#274657')],foreground=[('selected','white')])
        s.configure('Treeview.Heading',background=LINE,foreground=MUTED,font=(FONT,9,'bold'),padding=7,relief='flat')
        s.map('Treeview.Heading',background=[('active',LINE)])
        s.configure('Horizontal.TProgressbar',background=GREEN,troughcolor=LINE,borderwidth=0,thickness=5)
        self.configure(padx=24,pady=18)
        head=self.bar(self)
        self.label(head,'VaultLabz',17,GREEN,True).pack(side='left')
        self.label(head,'  AutoRig',17,TEXT,True).pack(side='left')
        self.advanced_btn=self.button(head,'Advanced',self.advanced)
        self.advanced_btn.pack(side='right')
        self.engine=self.button(head,'',self.pick_blender);self.engine.pack(side='right',padx=8)
        self.label(self,'Add characters, then export. Existing rigs keep their skeleton and animation.',10,MUTED).pack(anchor='w',pady=(5,14))
        bar=self.bar(self)
        self.add_btn=self.button(bar,'+  Add characters',self.pick,True);self.add_btn.pack(side='left')
        self.dir_btn=self.button(bar,'Add folder',self.pick_dir);self.dir_btn.pack(side='left',padx=8)
        self.remove_btn=self.button(bar,'Remove',self.remove);self.remove_btn.pack(side='left')
        self.count=self.label(bar,color=MUTED);self.count.pack(side='right')
        foot=self.bar(self,side='bottom',pady=(12,0))
        self.run_btn=self.button(foot,'Export rigs',self.start,True);self.run_btn.pack(side='right')
        self.cancel=self.button(foot,'Stop',self.cancel_run)
        self.status=self.label(foot,'Choose a character to begin.',color=MUTED)
        self.status.pack(side='left',fill='x',expand=True)
        self.progress=ttk.Progressbar(self,maximum=1,length=50);self.progress.pack(side='bottom',fill='x',pady=(13,0))
        settings=self.bar(self,side='bottom',pady=(12,0))
        self.label(settings,'Export',bold=True).pack(side='left')
        self.checks=[]
        for f,var in self.formats.items():
            cb=tk.Checkbutton(settings,text=f.upper(),variable=var,command=self.refresh,
                bg=BG,fg=TEXT,selectcolor=LINE,activebackground=BG,activeforeground=GREEN,
                font=(FONT,10),highlightthickness=0)
            cb.pack(side='left',padx=(8,0));self.checks.append(cb)
        self.location=self.button(settings,'Change folder',self.change);self.location.pack(side='right')
        self.dest=self.label(settings,color=MUTED);self.dest.pack(side='right',padx=10)
        actions=self.bar(self,CARD,side='bottom')
        self.actions=[]
        for title,handler in [('Blender',self.open_rig),('Folder',self.folder),
                              ('Save ZIP',self.save_zip),('Report',self.report),('Run again',self.repeat),('Preview / Export',self.tools)]:
            btn=self.button(actions,title,handler);btn.pack(side='left',padx=(8,0),pady=9)
            self.actions.append(btn)
        self.note=self.label(self,color=MUTED);self.note.pack(side='bottom',fill='x',pady=(4,6))
        area=tk.Frame(self,bg=CARD);area.pack(fill='both',expand=True,pady=(10,0))
        self.table=ttk.Treeview(area,columns=('name','state','detail'),show='headings',selectmode='browse',height=4)
        for key,title,w in [('name','Character',315),('state','Status',122),('detail','Details',345)]:
            self.table.heading(key,text=title,anchor='w')
            self.table.column(key,width=w,minwidth=85,stretch=key!='state')
        for state,c in [('Ready',GREEN),('Review',GOLD),('Stopped',MUTED)]:self.table.tag_configure(state,foreground=c)
        scroll=ttk.Scrollbar(area,command=self.table.yview)
        self.table.configure(yscrollcommand=scroll.set)
        scroll.pack(side='right',fill='y');self.table.pack(fill='both',expand=True)
        self.empty=tk.Frame(area,bg=CARD)
        self.label(self.empty,'Choose one character or a whole folder',13,TEXT,True).pack()
        self.label(self.empty,'   /   '.join(LABELS),10,MUTED).pack(pady=6)
        self.table.bind('<<TreeviewSelect>>',lambda e:self.refresh())
        self.table.bind('<Double-1>',lambda e:self.open_rig() if self.table.identify_row(e.y) else None)
        self.locked=[self.add_btn,self.dir_btn,self.engine,self.advanced_btn,self.location,*self.checks]

    def selected(self):
        keys=self.table.selection()
        return self.rows.get(keys[0]) if keys else None

    def refresh(self):
        item=self.selected()
        ready=item and item.state=='Ready'
        pending=sum(i.state!='Ready' for i in self.rows.values())
        self.count.config(text=f'{len(self.rows)-pending} of {len(self.rows)} ready')
        self.engine.config(text='Blender found' if self.blender else 'Locate Blender',fg=GREEN if self.blender else GOLD)
        self.dest.config(text=str(self.out) if len(str(self.out))<=32 else '…'+str(self.out)[-31:])
        self.note.config(text=(item.note or (str(item.path) if len(str(item.path))<90 else '…'+str(item.path)[-85:])) if item else 'BLEND keeps native controls. FBX and GLB are for interchange.')
        if self.rows:self.empty.place_forget()
        else:self.empty.place(relx=.5,rely=.6,anchor='center')
        def enable(widget,flag):widget.configure(state='normal' if flag else 'disabled')
        for w in self.locked:enable(w,not self.busy)
        enable(self.remove_btn,item and not self.busy)
        for w,flag in zip(self.actions,[ready and 'character.blend' in item.exports,item and item.folder,ready,
                        item and item.folder and (item.folder/'report.html').exists(),item and item.state!='Queued',ready]):
            enable(w,flag and not self.busy)
        enable(self.run_btn,self.rows and not self.busy)
        self.run_btn.configure(command=self.start if pending else self.save_all,
            bg=LINE if self.busy else GREEN)
        self.run_btn.config(text="Save all as ZIP" if self.rows and not pending else 'Retry remaining' if pending and all(i.state!='Queued' for i in self.rows.values()) else 'Export rigs')
        if not self.busy:self.progress.configure(maximum=max(1,len(self.rows)),value=len(self.rows)-pending)

    def draw(self,key):
        i=self.rows[key];self.table.item(key,values=(i.path.name,i.state,i.detail),tags=(i.state,))

    def add(self,paths):
        if self.busy or not paths:self.refresh();return
        existing={i.path for i in self.rows.values()}
        added=[]
        try:
            for p in model_files(paths):
                if p in existing:continue
                key=self.table.insert('','end')
                self.rows[key]=Item(p,detail=f'{p.suffix[1:].upper()}   ·   {p.stat().st_size/1048576:.1f} MB')
                self.draw(key);added.append(key)
        except OSError as exc:self.status.config(text=str(exc));self.refresh();return
        skipped=refused(paths)
        if added:
            self.table.selection_set(added[0]);self.table.see(added[0])
        if skipped:self.status.config(text=skipped[0])
        elif added:self.status.config(text='Ready to export. Originals stay unchanged.')
        else:self.status.config(text='No new supported characters found.')
        self.refresh()

    def pick(self):
        if not self.busy:self.add(filedialog.askopenfilenames(filetypes=[('3D characters',PATTERN),('All files','*')]))
    def pick_dir(self):
        folder=filedialog.askdirectory()
        if folder:self.add([folder])
    def remove(self):
        if self.busy or not self.selected():return
        key=self.table.selection()[0];self.table.delete(key);self.rows.pop(key)
        if self.rows:self.table.selection_set(next(iter(self.rows)))
        self.status.config(text='Removed from queue. Saved files are unchanged.');self.refresh()
    def change(self):
        path=filedialog.askdirectory(initialdir=str(self.out if self.out.exists() else ROOT))
        if path:self.out=Path(path);self.refresh()
    def pick_blender(self):
        path=filedialog.askopenfilename(title='Choose Blender executable')
        if path:self.blender=path;self.refresh()

    def advanced(self):
        args=[sys.executable,str(ROOT/'desktop.py'),self.blender,str(self.out),*[str(i.path) for i in self.rows.values() if i.state!='Ready']]
        self.spawn(args)
    def spawn(self,args):
        try:subprocess.Popen(args)
        except OSError as exc:messagebox.showerror('Could not open',str(exc))
    def folder(self):
        p=self.selected().folder
        if sys.platform=='win32':os.startfile(str(p))
        else:self.spawn(['open' if sys.platform=='darwin' else 'xdg-open',str(p)])
    def report(self):webbrowser.open((self.selected().folder/'report.html').as_uri())
    def open_rig(self):
        i=self.selected()
        if self.busy or not i or 'character.blend' not in i.exports:return
        args=[self.blender,'--disable-autoexec',str(i.folder/'character.blend')]
        if i.detail.startswith('New'):args+=['--python',str(ROOT/'engine'/'rig_tools.py')]
        self.spawn(args)
    def tools(self):
        item=self.selected()
        if self.busy or not item:return
        new=item.detail.startswith('New')
        menu=tk.Menu(self,tearoff=False,bg=CARD,fg=TEXT,activebackground=LINE,activeforeground=GREEN)
        if 'character.blend' in item.exports:
            for clip in (['Walk','Run','Crouch','Jump'] if new else ['Source']):
                menu.add_command(label='Preview   /   '+clip,command=lambda c=clip:self.preview(item,c))
            if new:menu.add_command(label='Inspect skin weights',command=lambda:self.preview(item,'Weights'))
        else:menu.add_command(label='Include BLEND for motion preview',state='disabled')
        if new:
            menu.add_separator()
            if 'character.glb' in item.exports:
                for preset in ('Unity','Unreal','Godot','Mixamo'):
                    menu.add_command(label=preset+' names   /   '+('GLB' if preset=='Godot' else 'FBX'),
                                     command=lambda t=preset:self.game(item,t))
            else:menu.add_command(label='Include GLB for bone naming presets',state='disabled')
        b=self.actions[-1]
        if hasattr(self,"tool_menu"):self.tool_menu.destroy()
        self.tool_menu=menu
        menu.tk_popup(b.winfo_rootx(),b.winfo_rooty()+b.winfo_height())

    def preview(self,item,clip):
        from resources import worker_count
        self.spawn([self.blender,'--factory-startup','--disable-autoexec','-t',str(worker_count()),
                    '--python',str(ROOT/'engine'/'preview.py'),'--',str(item.folder/'character.blend'),clip])

    def game(self,item,preset):
        from resources import worker_count,worker_env
        ext='.glb' if preset=='Godot' else '.fbx'
        path=filedialog.asksaveasfilename(defaultextension=ext,initialfile=item.path.stem+'-'+preset+ext,
                                          filetypes=[(preset,'*'+ext)])
        if not path:return
        dest=Path(path).resolve()
        if dest.suffix.lower()!=ext or any(dest==i.path or (i.folder and dest.parent==i.folder.resolve()) for i in self.rows.values()):
            self.status.config(text='Choose a separate '+ext+' file outside the job folders.');return
        self.busy=self.packing=True;self.refresh();self.status.config(text='Checking '+preset+' export in Blender…')
        def task():
            cmd=[self.blender,'--background','--factory-startup','--disable-autoexec','-t',str(worker_count()),
                 '--python-exit-code','1','--python',str(ROOT/'engine'/'game.py'),'--',
                 str(item.folder/'character.glb'),preset,str(dest)]
            try:
                with (item.folder/(preset+'.log')).open('w',encoding='utf8') as f:
                    subprocess.run(cmd,env=worker_env(),stdout=f,stderr=subprocess.STDOUT,check=True,
                                   creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                msg='Saved '+dest.name
            except (OSError,subprocess.SubprocessError):
                msg='Check '+preset+'.log in the job folder. The original rig is unchanged.'
            self.events.put(('packed',msg))
        threading.Thread(target=task,daemon=True).start()

    def save_all(self):
        self.save_zip(list(self.rows.values()))
    def save_zip(self,items=None):
        items=items or [self.selected()]
        name=items[0].path.stem+'-rig.zip' if len(items)==1 else 'VaultLabz-rigs.zip'
        path=filedialog.asksaveasfilename(defaultextension='.zip',filetypes=[('ZIP archive','*.zip')],initialfile=name)
        if not path:return
        if Path(path).suffix.lower()!='.zip':
            self.status.config(text='Choose a .zip filename.');return
        self.busy=self.packing=True;self.refresh();self.status.config(text='Packing verified exports…')
        def task():
            try:package(items,path);msg='Saved '+Path(path).name
            except Exception as exc:msg='ZIP could not be saved. '+str(exc)
            self.events.put(('packed',msg))
        threading.Thread(target=task,daemon=True).start()

    def repeat(self):self.start(self.table.selection())
    def start(self,keys=None):
        if self.busy:return
        todo=[(k,self.rows[k].path) for k in keys] if keys else [(k,i.path) for k,i in self.rows.items() if i.state!='Ready']
        if not todo:return
        formats=[f for f,var in self.formats.items() if var.get()]
        if not formats:self.status.config(text='Select at least one export format.');return
        if not Path(self.blender).is_file():
            self.status.config(text='Install Blender 4.3 or choose its executable.');self.pick_blender()
            if not Path(self.blender).is_file():return
        try:
            self.out.mkdir(parents=True,exist_ok=True)
            with tempfile.TemporaryFile(dir=self.out):pass
        except OSError:
            self.status.config(text='Choose a writable output folder.');return
        try:PREFS.write_text(json.dumps(dict(folder=str(self.out),formats=formats)),encoding='utf-8')
        except OSError:pass
        self.busy=True;self.stop.clear()
        self.cancel.pack(side='right',padx=8,before=self.status)
        self.refresh();self.progress.config(maximum=len(todo),value=0)
        self.started=time.monotonic()
        def process(p):
            self.proc=p
            if self.stop.is_set() and p:self.terminate()
        def task():
            for n,(key,path) in enumerate(todo,1):
                if self.stop.is_set():break
                self.events.put(('begin',key,n,len(todo)))
                def emit(line,k=key):
                    if line.startswith('AUTORIG | '):
                        info=line[10:]
                        if info.startswith('Importing '):info='Reading character'
                        if not info.startswith(('RESULT','REJECTED')):self.events.put(('stage',k,info))
                try:
                    if not path.is_file() or not path.stat().st_size:raise ValueError('Source is empty or missing. Choose the original file.')
                    dest,data=run_job(self.blender,path,self.out,formats,emit=emit,on_process=process)
                except Exception as exc:dest,data=None,dict(error=str(exc))
                self.events.put(('result',key,dest,data,self.stop.is_set(),n))
            self.events.put(('done',))
        threading.Thread(target=task,daemon=True).start()

    def terminate(self):
        p=self.proc
        if p and p.poll() is None:
            try:p.terminate()
            except OSError:pass
    def cancel_run(self):
        self.stop.set();self.terminate();self.status.config(text='Stopping after cleanup…')
    def poll(self):
        while not self.events.empty():
            kind,*args=self.events.get()
            if kind=='begin':
                k,n,total=args
                i=self.rows[k];i.state='Working';i.detail='Starting Blender';i.note=''
                i.folder=None;i.exports=()
                self.table.selection_set(k);self.table.see(k);self.draw(k)
                self.position=f'Character {n} of {total}'
            elif kind=='stage':
                k,detail=args
                self.rows[k].detail=detail;self.draw(k)
            elif kind=='result':
                k,dest,data,cancelled,n=args
                i=self.rows[k];i.folder=dest
                if data.get('status')=='PASS':
                    i.exports=tuple(data['exports']);i.state='Ready'
                    source='source_frames' in data
                    i.detail=('Preserved' if source else 'New rig')+'   ·   '+str(data['fit']['bone_count'])+' bones'
                    i.note=('Original skin and animation retained.' if source else ('Skin refined and verified.' if data.get('refinement',{}).get('accepted') else 'New body rig verified.'))+'    '+', '.join(Path(s).suffix[1:].upper() for s in i.exports)
                elif cancelled:
                    i.state='Stopped';i.detail='Ready to retry'
                else:
                    i.state='Review';i.detail='Select for next steps';i.note=guidance(data.get('error',''))
                self.progress.config(value=n);self.draw(k);self.refresh()
            elif kind=='done':
                self.busy=False;self.cancel.pack_forget()
                n=sum(i.state=='Ready' for i in self.rows.values())
                self.status.config(text=f'{n} of {len(self.rows)} ready. '+('Select a character to open its exports.' if n==len(self.rows) else 'Select a remaining character for next steps.'))
                self.refresh()
            elif kind=='packed':
                self.busy=self.packing=False;self.status.config(text=args[0]);self.refresh()
        if self.busy and not self.packing and not self.stop.is_set():
            self.status.config(text=f'{getattr(self,"position","Starting")}   ·   {int(time.monotonic()-self.started)}s elapsed')
        if self.closing and not self.busy:self.destroy();return
        self.timer=self.after(90,self.poll)
    def close(self):
        if self.busy:
            self.closing=True
            if not self.packing:self.cancel_run()
        else:
            self.after_cancel(self.timer)
            self.destroy()

def launch(inputs=()):
    app=Quick(inputs);app.refresh();app.mainloop()
