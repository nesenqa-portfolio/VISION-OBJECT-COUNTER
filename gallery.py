"""Review/edit saved annotations (with local data only)."""
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image,ImageTk
import core

class Gallery:
    def __init__(self,parent,refresh):
        self.refresh=refresh; self.files=core.all_samples(); self.i=0; self.rows=[]; self.drag=None
        if not self.files:
            messagebox.showinfo("Muestras","Aún no hay imágenes guardadas."); return
        self.win=tk.Toplevel(parent); self.win.title("Vision Object Counter · Revisión de muestras")
        self.win.geometry("1000x720"); self.win.transient(parent); self.win.grab_set()
        bar=ttk.Frame(self.win,padding=10); bar.pack(fill="x")
        self.status=tk.StringVar()
        ttk.Label(bar,textvariable=self.status).pack(side="left")
        for text,cmd in [("Anterior",lambda:self.move(-1)),("Siguiente",lambda:self.move(1)),("Borrar imagen",self.remove_image),("Cerrar",self.close)]:
            ttk.Button(bar,text=text,command=cmd).pack(side="left",padx=4)
        body=ttk.Frame(self.win,padding=8); body.pack(fill="both",expand=True)
        side=ttk.Frame(body,width=235); side.pack(side="left",fill="y")
        side.pack_propagate(False)
        self.label=tk.StringVar()
        ttk.Label(side,text="Etiqueta del nuevo recuadro").pack(anchor="w")
        self.names={x["name"]:x["id"] for x in core.labels()}
        ttk.Combobox(side,textvariable=self.label,values=list(self.names),state="readonly").pack(fill="x")
        self.boxes=tk.Listbox(side,height=10,exportselection=False); self.boxes.pack(fill="x",pady=8)
        ttk.Label(side,text="Dibuja un recuadro sobre la imagen para agregarlo. Selecciona uno de la lista para quitarlo.",wraplength=225).pack(anchor="w")
        ttk.Button(side,text="Quitar recuadro seleccionado",command=self.remove_box).pack(fill="x",pady=5)
        ttk.Button(side,text="Guardar correcciones",command=self.save).pack(fill="x",pady=5)
        ttk.Button(side,text="Restaurar anotación guardada",command=self.load).pack(fill="x",pady=5)
        self.canvas=tk.Canvas(body,bg="#172c34",highlightthickness=0); self.canvas.pack(side="left",fill="both",expand=True)
        self.canvas.bind("<Configure>",lambda e:self.draw())
        self.canvas.bind("<ButtonPress-1>",self.start); self.canvas.bind("<B1-Motion>",self.motion); self.canvas.bind("<ButtonRelease-1>",self.end)
        self.win.protocol("WM_DELETE_WINDOW",self.close)
        self.load()
    def load(self):
        if not self.files: self.win.destroy(); return
        path=self.files[self.i]
        self.image=Image.open(path).convert("RGB")
        self.rows=core.annotation_rows(path); self.drag=None
        self.label.set(next((n for n,k in self.names.items() if self.rows and k==self.rows[0]["label_id"]),""))
        self.status.set(f"{self.i+1} / {len(self.files)}")
        self.draw()
    def draw(self):
        if not hasattr(self,"image"): return
        w,h=self.image.size; cw=max(2,self.canvas.winfo_width()); ch=max(2,self.canvas.winfo_height())
        sc=min(cw/w,ch/h); sw,sh=max(1,int(w*sc)),max(1,int(h*sc))
        x,y=(cw-sw)//2,(ch-sh)//2; self.geo=(x,y,sc,w,h)
        self.photo=ImageTk.PhotoImage(self.image.resize((sw,sh)))
        self.canvas.delete("all"); self.canvas.create_image(x,y,image=self.photo,anchor="nw")
        self.boxes.delete(0,"end")
        for j,obj in enumerate(self.rows):
            name=next((n for n,k in self.names.items() if k==obj["label_id"]),"Desconocido")
            self.boxes.insert("end",f"{j+1}. {name}")
            cx,cy,bw,bh=obj["box"]
            a,b=x+(cx-bw/2)*w*sc,y+(cy-bh/2)*h*sc
            self.canvas.create_rectangle(a,b,x+(cx+bw/2)*w*sc,y+(cy+bh/2)*h*sc,outline="#57ef9b",width=2)
            self.canvas.create_text(a,b,anchor="sw",text=name,fill="white")
    def point(self,e):
        x,y,s,w,h=self.geo
        return max(0,min(w,(e.x-x)/s)),max(0,min(h,(e.y-y)/s))
    def start(self,e):
        self.drag=(e.x,e.y,self.point(e))
    def motion(self,e):
        if self.drag:
            self.canvas.delete("preview")
            self.canvas.create_rectangle(self.drag[0],self.drag[1],e.x,e.y,outline="yellow",width=2,tags="preview")
    def end(self,e):
        if not self.drag: return
        try:
            if self.label.get() not in self.names: raise ValueError("Selecciona una etiqueta.")
            self.rows.append({"label_id":self.names[self.label.get()],"box":list(core.yolo_box((*self.drag[2],*self.point(e)),*self.image.size))})
        except Exception as exc: messagebox.showerror("Anotación",str(exc))
        self.drag=None; self.draw()
    def remove_box(self):
        selected=self.boxes.curselection()
        if selected: self.rows.pop(selected[0]); self.draw()
    def save(self):
        if not self.rows: return messagebox.showinfo("Anotación","Debe quedar al menos un objeto. Si no sirve, elimina la imagen.")
        path=self.files[self.i]
        meta=core.read_json(path.with_suffix(".json"),{})
        meta.update({"box":list(self.rows[0]["box"]),"objects":self.rows})
        core.write_json(path.with_suffix(".json"),meta)
        self.refresh(); self.status.set(f"{self.i+1}/{len(self.files)} · Guardado")
    def move(self,delta):
        if self.rows!=core.annotation_rows(self.files[self.i]) and not messagebox.askyesno("Cambios sin guardar","¿Descartar cambios de esta imagen?"): return
        self.i=max(0,min(len(self.files)-1,self.i+delta)); self.load()
    def close(self):
        if self.files and self.rows!=core.annotation_rows(self.files[self.i]) and not messagebox.askyesno("Cambios sin guardar","¿Cerrar sin guardar los cambios?"): return
        self.win.destroy()
    def remove_image(self):
        if not messagebox.askyesno("Eliminar muestra","¿Eliminar definitivamente esta foto y sus anotaciones?"): return
        p=self.files.pop(self.i); p.unlink(); p.with_suffix(".json").unlink()
        self.i=max(0,min(self.i,len(self.files)-1)); self.refresh(); self.load()
