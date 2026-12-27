"""Vision Object Counter — local desktop application."""
import sys

# A read-only synthetic example is available before importing GUI/ML libraries.
if __name__ == "__main__" and sys.argv[1:] == ["--demo"]:
    from demo import main
    main()
    raise SystemExit(0)

import time, threading, subprocess, queue, uuid, os, json, webbrowser
from collections import Counter
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import cv2
import numpy as np
from PIL import Image, ImageTk, ImageDraw, ImageFont
from core import (ROOT, DATA, MIN_SAMPLES, labels, add_label, samples, save_sample, all_samples, annotation_rows, read_json, write_json,
                  yolo_box, current_model, LineCounter, log_counts, history, export_history)

from capture import TemplateFollow
from inference import Inference
import storage
import cloud_jobs
from training_engine import PROFILES, validate_options

POSES = ["Frente / vista principal", "Gira 45° a la izquierda", "Gira 45° a la derecha",
         "Parte posterior", "Vista superior o inclinada", "Vista inferior o lateral",
         "Acerca el objeto", "Aleja el objeto", "Cambia la posición en la imagen",
         "Cambia el fondo o la iluminación"]
BG="#f2f5f7"; INK="#17333a"; TEAL="#097d76"; MUTED="#53676d"

class App:
    def __init__(self, root):
        self.root=root
        root.title("Vision Object Counter • v1.2")
        root.geometry("1250x830"); root.minsize(990,680)
        root.configure(bg=BG)
        style=ttk.Style(root); style.theme_use("clam")
        style.configure("TFrame",background=BG)
        style.configure("TLabel",background=BG,foreground=INK,font=("Segoe UI",10))
        style.configure("Header.TLabel",font=("Segoe UI",17,"bold"))
        style.configure("Big.TLabel",font=("Segoe UI",26,"bold"),foreground=TEAL)
        style.configure("Hint.TLabel",foreground=MUTED,font=("Segoe UI",10))
        style.configure("TButton",font=("Segoe UI",10),padding=(8,7))
        style.configure("Accent.TButton",background=TEAL,foreground="white",font=("Segoe UI",10,"bold"))
        style.map("Accent.TButton",background=[("active","#086864")])
        style.configure("TNotebook",background=BG,borderwidth=0)
        style.configure("TNotebook.Tab",padding=(22,10),font=("Segoe UI",10,"bold"))
        style.configure("TCheckbutton",background=BG,foreground=INK)
        style.configure("Treeview",rowheight=27,font=("Segoe UI",10))
        self.cap=None; self.frame=None; self.freeze=None; self.rect=None; self.start_drag=None
        self.render_geo=None; self.photo=None; self.sample_label=None; self.pose_index=0
        self.session_target=10; self.sample_saved=0; self.deadline=None
        self.model=None; self.active=False; self.counter=None; self.session=None
        self.count_mode=None; self.selected=[]; self.last_counts=Counter(); self.line_points=[]
        self.drawing_line=False; self.line_norm=[(.50,.12),(.50,.88)]
        self.training=None; self.logs=queue.Queue(); self.closing=False; self.cloud_busy=False
        self.burst_tracker=None; self.pending=[]; self.reviewing=False; self.extra_boxes=[]
        self.worker=None; self.retired_worker=None; self.processed_frame=None; self.last_stamp=None; self.camera_stamp=0
        self.status=tk.StringVar(value="Selecciona una cámara y pulsa Conectar.")
        self.camera_index=tk.StringVar(value="0")
        self.sample_status=tk.StringVar(value="Registra una etiqueta para empezar.")
        self.count_status=tk.StringVar(value="Entrena un modelo antes de contar.")
        self.count_summary=tk.StringVar(value="—")
        top=ttk.Frame(root,padding=(18,10)); top.pack(fill="x")
        ttk.Label(top,text="Vision Object Counter",style="Header.TLabel").pack(side="left")
        ttk.Label(top,text="Cámara USB / índice:").pack(side="left",padx=(30,6))
        ttk.Entry(top,textvariable=self.camera_index,width=5).pack(side="left")
        ttk.Button(top,text="Conectar",command=self.connect).pack(side="left",padx=5)
        ttk.Button(top,text="Desconectar",command=self.disconnect).pack(side="left")
        ttk.Label(root,textvariable=self.status,style="Hint.TLabel",padding=(18,2)).pack(fill="x")
        self.tabs=ttk.Notebook(root); self.tabs.pack(fill="both",expand=True,padx=16,pady=(4,16))
        self.sample_tab=ttk.Frame(self.tabs,padding=10); self.count_tab=ttk.Frame(self.tabs,padding=10)
        self.history_tab=ttk.Frame(self.tabs,padding=10); self.train_tab=ttk.Frame(self.tabs,padding=16); self.storage_tab=ttk.Frame(self.tabs,padding=16)
        self.tabs.add(self.sample_tab,text="1  Muestras")
        self.tabs.add(self.count_tab,text="2  Conteo")
        self.tabs.add(self.history_tab,text="3  Historial")
        self.tabs.add(self.train_tab,text="Entrenamiento")
        self.tabs.add(self.storage_tab,text="Almacenamiento")
        self.make_samples(); self.make_count(); self.make_history(); self.make_training(); self.make_storage()
        self.tabs.bind("<<NotebookTabChanged>>",self.on_tab)
        self.refresh_labels(); self.refresh_history(); self.refresh_storage(); self.refresh_metrics()
        root.protocol("WM_DELETE_WINDOW",self.close)
        for canvas in (self.sample_canvas,self.count_canvas):
            canvas.create_text(22,22,anchor="nw",text="Conecta la cámara para comenzar.",fill="white",font=("Segoe UI",15))
        root.after(20,self.tick)

    def side_and_canvas(self, parent):
        holder=ttk.Frame(parent,width=350,padding=(0,0,10,0)); holder.pack(side="left",fill="y")
        holder.pack_propagate(False)
        scrolling=tk.Canvas(holder,bg=BG,highlightthickness=0)
        sb=ttk.Scrollbar(holder,orient="vertical",command=scrolling.yview)
        sb.pack(side="right",fill="y"); scrolling.pack(side="left",fill="both",expand=True)
        scrolling.configure(yscrollcommand=sb.set)
        sidebar=ttk.Frame(scrolling,padding=(0,0,6,0))
        window=scrolling.create_window((0,0),window=sidebar,anchor="nw")
        sidebar.bind("<Configure>",lambda e:scrolling.configure(scrollregion=scrolling.bbox("all")))
        scrolling.bind("<Configure>",lambda e:scrolling.itemconfigure(window,width=e.width))
        canvas=tk.Canvas(parent,bg="#172c34",highlightthickness=0); canvas.pack(side="left",fill="both",expand=True)
        return sidebar,canvas

    def heading(self, parent, text):
        ttk.Label(parent,text=text,style="Header.TLabel").pack(anchor="w",pady=(4,9))

    def button(self,parent,text,command,accent=False):
        b=ttk.Button(parent,text=text,command=command,style="Accent.TButton" if accent else "TButton")
        b.pack(fill="x",pady=3); return b

    def hint(self,parent,text=None,var=None):
        ttk.Label(parent,text=text,textvariable=var,style="Hint.TLabel",wraplength=295,justify="left").pack(fill="x",pady=5)

    def make_samples(self):
        toolbar=ttk.Frame(self.sample_tab,padding=(0,0,0,8)); toolbar.pack(fill="x")
        ttk.Button(toolbar,text="Iniciar muestras",command=self.begin_samples,style="Accent.TButton").pack(side="left",padx=(0,5))
        self.accept_btn=ttk.Button(toolbar,text="Guardar / continuar",command=self.accept_sample); self.accept_btn.pack(side="left",padx=5)
        ttk.Button(toolbar,text="Descartar foto / revisar ráfaga",command=self.discard_capture).pack(side="left",padx=5)
        ttk.Button(toolbar,text="Terminar",command=self.stop_samples).pack(side="left",padx=5)
        self.sample_progress=tk.StringVar(value="Sin sesión")
        ttk.Label(toolbar,textvariable=self.sample_progress,style="Big.TLabel").pack(side="right")
        s,self.sample_canvas=self.side_and_canvas(self.sample_tab)
        self.heading(s,"Registrar objetos")
        ttk.Label(s,text="Etiqueta nueva o existente").pack(anchor="w")
        self.label_var=tk.StringVar()
        self.label_combo=ttk.Combobox(s,textvariable=self.label_var)
        self.label_combo.pack(fill="x",pady=4)
        self.label_combo.bind("<<ComboboxSelected>>",lambda _: self.update_sample_label())
        self.button(s,"Registrar / seleccionar etiqueta",self.register)
        self.sample_total=tk.StringVar(value="0 muestras guardadas")
        ttk.Label(s,textvariable=self.sample_total).pack(anchor="w",pady=4)
        options=ttk.Frame(s); options.pack(fill="x",pady=3)
        self.target_var=tk.StringVar(value="40"); self.seconds_var=tk.StringVar(value="3")
        ttk.Label(options,text="Capturas").grid(row=0,column=0,sticky="w")
        ttk.Entry(options,textvariable=self.target_var,width=7).grid(row=1,column=0,sticky="w")
        ttk.Label(options,text="Cuenta regresiva (s)").grid(row=0,column=1,sticky="w",padx=12)
        ttk.Entry(options,textvariable=self.seconds_var,width=7).grid(row=1,column=1,sticky="w",padx=12)
        self.capture_var=tk.StringVar(value="Ráfaga asistida")
        ttk.Label(s,text="Modo de captura").pack(anchor="w",pady=(5,0))
        ttk.Combobox(s,textvariable=self.capture_var,values=["Ráfaga asistida","Manual / varios objetos"],state="readonly").pack(fill="x")
        advanced=ttk.Frame(s); advanced.pack(fill="x",pady=4)
        self.burst_var=tk.StringVar(value="8"); self.interval_var=tk.StringVar(value="0.8")
        ttk.Label(advanced,text="Fotos por ráfaga").grid(row=0,column=0,sticky="w")
        ttk.Entry(advanced,textvariable=self.burst_var,width=7).grid(row=1,column=0,sticky="w")
        ttk.Label(advanced,text="Intervalo (s)").grid(row=0,column=1,sticky="w",padx=12)
        ttk.Entry(advanced,textvariable=self.interval_var,width=7).grid(row=1,column=1,padx=12,sticky="w")
        self.hint(s,var=self.sample_status)
        self.hint(s,"Ráfaga: marca una vez, mueve suavemente y revisa las fotos. Manual: etiqueta todos los objetos visibles.")
        actions=ttk.Frame(s); actions.pack(fill="x")
        ttk.Button(actions,text="Repetir",command=self.retry_sample).pack(side="left",padx=3)
        self.extra_var=tk.StringVar()
        ttk.Label(s,text="Etiqueta del siguiente recuadro (modo manual)").pack(anchor="w")
        self.extra_combo=ttk.Combobox(s,textvariable=self.extra_var,state="readonly"); self.extra_combo.pack(fill="x")
        self.button(s,"Añadir otro objeto a la foto",self.add_box)
        self.button(s,"Revisar muestras guardadas",self.open_gallery)
        self.sample_canvas.bind("<ButtonPress-1>",self.drag_start)
        self.sample_canvas.bind("<B1-Motion>",self.drag_move)
        self.sample_canvas.bind("<ButtonRelease-1>",self.drag_end)

    def make_training(self):
        s=self.train_tab
        self.heading(s,"Entrenamiento local o en la nube")
        toolbar=ttk.Frame(s); toolbar.pack(fill="x",pady=(0,8))
        ttk.Label(toolbar,text="Perfil").pack(side="left",padx=(0,8))
        self.profile_train=tk.StringVar(value="Equilibrado")
        profile=ttk.Combobox(toolbar,textvariable=self.profile_train,values=list(PROFILES),state="readonly",width=15)
        profile.pack(side="left"); profile.bind("<<ComboboxSelected>>",lambda _:self.apply_train_profile())
        self.use_active=tk.BooleanVar(value=current_model() is not None)
        ttk.Checkbutton(toolbar,text="Continuar desde los pesos del modelo activo",variable=self.use_active).pack(side="left",padx=20)
        self.train_source=tk.StringVar(value="")
        ttk.Label(s,textvariable=self.train_source,style="Hint.TLabel").pack(anchor="w")
        train_opts=ttk.Frame(s); train_opts.pack(fill="x",pady=7)
        self.epochs_var=tk.StringVar(); self.device_var=tk.StringVar(value="auto")
        self.train_img=tk.StringVar(); self.train_arch=tk.StringVar(value="yolo11n.pt"); self.batch_var=tk.StringVar()
        self.patience_var=tk.StringVar(); self.workers_var=tk.StringVar(); self.cache_var=tk.StringVar(); self.freeze_var=tk.StringVar()
        self.amp_var=tk.BooleanVar(); self.final_val_var=tk.BooleanVar()
        options=[
            ("Épocas",self.epochs_var,None),("Dispositivo local",self.device_var,["auto","cpu","0"]),
            ("Resolución",self.train_img,["320","416","640","960"]),("Modelo base",self.train_arch,["yolo11n.pt","yolo11s.pt"]),
            ("Lote",self.batch_var,["Auto (-1)","2","4","8","16","32"]),("Paciencia",self.patience_var,None),
            ("Workers",self.workers_var,["0","2","4","8"]),("Caché",self.cache_var,["auto","ram","disk","off"]),
            ("Congelar capas",self.freeze_var,["0","10"])]
        for i,(title,var,values) in enumerate(options):
            r=(i//5)*2; c=i%5
            ttk.Label(train_opts,text=title).grid(row=r,column=c,sticky="w",padx=(0,12),pady=(4,0))
            field=ttk.Entry(train_opts,textvariable=var,width=12) if values is None else ttk.Combobox(train_opts,textvariable=var,values=values,state="readonly",width=12)
            field.grid(row=r+1,column=c,padx=(0,12),sticky="w")
        row=ttk.Frame(s); row.pack(fill="x",pady=4)
        ttk.Checkbutton(row,text="AMP en GPU",variable=self.amp_var).pack(side="left",padx=(0,15))
        ttk.Checkbutton(row,text="Validación extra de best.pt",variable=self.final_val_var).pack(side="left",padx=(0,15))
        self.auto_cleanup=tk.BooleanVar(value=True)
        ttk.Checkbutton(row,text="Limpiar copias temporales",variable=self.auto_cleanup).pack(side="left")
        self.apply_train_profile()
        actions=ttk.Frame(s); actions.pack(fill="x",pady=8)
        ttk.Button(actions,text="Entrenar en este equipo",command=self.start_training,style="Accent.TButton").pack(side="left",padx=(0,6))
        ttk.Button(actions,text="1. Exportar trabajo",command=self.export_cloud).pack(side="left",padx=6)
        ttk.Button(actions,text="2. Abrir Google Colab",command=lambda:webbrowser.open("https://colab.research.google.com/")).pack(side="left",padx=6)
        ttk.Button(actions,text="3. Importar resultado",command=self.import_cloud).pack(side="left",padx=6)
        self.cloud_status=tk.StringVar(value="Nube: abre Vision_Training_Colab.ipynb del ZIP en Colab. El programa no sube fotografías automáticamente.")
        ttk.Label(s,textvariable=self.cloud_status,wraplength=1050,style="Hint.TLabel").pack(anchor="w",pady=4)
        self.train_status=tk.StringVar(value=f"Mínimo {MIN_SAMPLES} imágenes útiles por clase, en dos grupos.")
        ttk.Label(s,textvariable=self.train_status,wraplength=1050,style="Hint.TLabel").pack(anchor="w")
        self.metrics_var=tk.StringVar(value="Sin métricas todavía.")
        ttk.Label(s,textvariable=self.metrics_var,wraplength=1050).pack(anchor="w",pady=8)
        self.train_log=tk.Text(s,height=12,font=("Consolas",9),bg="#e5ebed",fg=INK,wrap="word")
        self.train_log.pack(fill="both",expand=True)

    def apply_train_profile(self):
        p=PROFILES[self.profile_train.get()]
        for var,key in ((self.epochs_var,"epochs"),(self.train_img,"imgsz"),(self.patience_var,"patience"),
                        (self.workers_var,"workers"),(self.cache_var,"cache"),(self.freeze_var,"freeze")):
            var.set(str(p[key]))
        self.batch_var.set("Auto (-1)" if p["batch"]==-1 else str(p["batch"]))
        self.amp_var.set(p["amp"]); self.final_val_var.set(p["final_val"])
        self.train_arch.set("yolo11s.pt" if self.profile_train.get()=="Detalle" else "yolo11n.pt")

    def training_settings(self):
        return validate_options(dict(epochs=int(self.epochs_var.get()),imgsz=int(self.train_img.get()),
            batch=-1 if self.batch_var.get().startswith("Auto") else int(self.batch_var.get()),
            patience=int(self.patience_var.get()),workers=int(self.workers_var.get()),cache=self.cache_var.get(),
            amp=self.amp_var.get(),freeze=int(self.freeze_var.get()),final_val=self.final_val_var.get(),
            device=self.device_var.get(),base_model=self.train_arch.get(),use_active=self.use_active.get()))

    def export_cloud(self):
        if self.training or self.cloud_busy or self.sample_label: return messagebox.showinfo("Nube","Finaliza el proceso actual.")
        try: settings=self.training_settings()
        except Exception as exc: return messagebox.showerror("Configuración",str(exc))
        if settings["use_active"] and not current_model(): return messagebox.showinfo("Nube","No existe un modelo activo; desmarca la continuación.")
        if not messagebox.askyesno("Exportar trabajo","El ZIP incluirá imágenes etiquetadas y, si elegiste continuar, los pesos activos. Solo se subirán si tú cargas el ZIP en Colab. ¿Preparar el archivo?"): return
        filename=filedialog.asksaveasfilename(defaultextension=".zip",filetypes=[("ZIP","*.zip")],initialfile="vision_training_job.zip")
        if not filename: return
        self.cloud_busy=True
        self.cloud_status.set("Preparando dataset agrupado y empaquetando…")
        def task():
            try:
                job=cloud_jobs.export_job(filename,settings)
                self.logs.put(("cloud_done",("export",f"Trabajo {job['job_id'][:8]} exportado. Sube el ZIP al cuaderno de Colab.")))
            except Exception as exc: self.logs.put(("cloud_error",str(exc)))
        threading.Thread(target=task,daemon=True).start()

    def import_cloud(self):
        if self.training or self.cloud_busy or self.sample_label: return messagebox.showinfo("Nube","Finaliza el proceso actual.")
        filename=filedialog.askopenfilename(filetypes=[("ZIP","*.zip")])
        if not filename: return
        try: result,job,stale=cloud_jobs.inspect_result(filename)
        except Exception as exc: return messagebox.showerror("Importar resultado",str(exc))
        msg="Se verificará best.pt y se activará el nuevo modelo, conservando el anterior. Usa únicamente pesos que hayas entrenado tú o de una fuente de confianza."
        if stale: msg+="\nATENCIÓN: el modelo activo cambió tras exportar el trabajo. Si continúas, el resultado sustituirá al activo."
        if not messagebox.askyesno("Confirmar importación",msg+"\n¿Continuar?"): return
        self.stop_count()
        self.cloud_busy=True; self.cloud_status.set("Comprobando el archivo, etiquetas, hash y pesos…")
        def task():
            try:
                cloud_jobs.import_result(filename,allow_stale=stale)
                self.logs.put(("cloud_done",("import","Modelo de la nube importado y activo.")))
            except Exception as exc: self.logs.put(("cloud_error",str(exc)))
        threading.Thread(target=task,daemon=True).start()

    def make_count(self):
        toolbar=ttk.Frame(self.count_tab,padding=(0,0,0,8)); toolbar.pack(fill="x")
        self.start_btn=ttk.Button(toolbar,text="Iniciar detección",command=self.start_count,style="Accent.TButton"); self.start_btn.pack(side="left",padx=(0,5))
        self.snapshot_btn=ttk.Button(toolbar,text="Guardar medición",command=self.snapshot); self.snapshot_btn.pack(side="left",padx=5)
        ttk.Button(toolbar,text="Detener",command=self.stop_count).pack(side="left",padx=5)
        ttk.Label(toolbar,textvariable=self.count_summary,style="Big.TLabel").pack(side="right")
        s,self.count_canvas=self.side_and_canvas(self.count_tab)
        self.heading(s,"Modalidad")
        self.mode_var=tk.StringVar(value="muestral")
        ttk.Radiobutton(s,text="Muestral · contar lo visible",variable=self.mode_var,value="muestral",command=self.change_mode).pack(anchor="w")
        ttk.Radiobutton(s,text="Por línea · acumular cruces",variable=self.mode_var,value="linea",command=self.change_mode).pack(anchor="w")
        self.heading(s,"Objetos a detectar")
        self.model_state=tk.StringVar()
        self.hint(s,var=self.model_state)
        holder=ttk.Frame(s); holder.pack(fill="x")
        self.class_canvas=tk.Canvas(holder,bg=BG,height=135,highlightthickness=0)
        sb=ttk.Scrollbar(holder,orient="vertical",command=self.class_canvas.yview)
        self.class_canvas.configure(yscrollcommand=sb.set); sb.pack(side="right",fill="y"); self.class_canvas.pack(side="left",fill="x",expand=True)
        self.class_frame=ttk.Frame(self.class_canvas); self.class_canvas.create_window((0,0),window=self.class_frame,anchor="nw")
        self.class_frame.bind("<Configure>",lambda e:self.class_canvas.configure(scrollregion=self.class_canvas.bbox("all")))
        self.class_vars={}
        self.button(s,"Seleccionar todos los entrenados",self.select_all)
        self.conf_var=tk.DoubleVar(value=.45)
        ttk.Label(s,text="Confianza mínima").pack(anchor="w",pady=(7,0))
        tk.Scale(s,from_=.15,to=.9,resolution=.05,orient="horizontal",variable=self.conf_var,bg=BG,fg=INK,highlightthickness=0).pack(fill="x")
        self.direction_var=tk.StringVar(value="ambas")
        self.line_controls=ttk.Frame(s); self.line_controls.pack(fill="x")
        ttk.Label(self.line_controls,text="Dirección del cruce").pack(anchor="w")
        ttk.Combobox(self.line_controls,values=["ambas","- a +","+ a -"],state="readonly",textvariable=self.direction_var).pack(fill="x")
        self.button(self.line_controls,"Dibujar línea (2 clics)",self.prepare_line)
        self.hint(self.line_controls,"Los signos + y - aparecen a cada lado de la línea.")
        self.deadband_var=tk.StringVar(value="12"); self.confirm_var=tk.StringVar(value="2")
        self.tracker_var=tk.StringVar(value="bytetrack.yaml"); self.gap_var=tk.StringVar(value="1.5")
        settings=ttk.Frame(self.line_controls); settings.pack(fill="x")
        ttk.Label(settings,text="Zona muerta (px)").grid(row=0,column=0,sticky="w")
        ttk.Entry(settings,textvariable=self.deadband_var,width=7).grid(row=1,column=0,sticky="w")
        ttk.Label(settings,text="Frames estables").grid(row=0,column=1,sticky="w",padx=8)
        ttk.Entry(settings,textvariable=self.confirm_var,width=7).grid(row=1,column=1,padx=8,sticky="w")
        ttk.Label(self.line_controls,text="Seguimiento").pack(anchor="w")
        ttk.Combobox(self.line_controls,textvariable=self.tracker_var,values=["bytetrack.yaml","botsort.yaml"],state="readonly").pack(fill="x",pady=4)
        ttk.Label(self.line_controls,text="Pérdida máxima de seguimiento (s)").pack(anchor="w")
        ttk.Combobox(self.line_controls,textvariable=self.gap_var,values=["0.8","1.5","2.5","4.0"],state="readonly").pack(fill="x")
        self.profile_var=tk.StringVar(value="Equilibrado (640)")
        self.infer_device=tk.StringVar(value="auto")
        self.perf_label=ttk.Label(s,text="Rendimiento de detección"); self.perf_label.pack(anchor="w",pady=(6,0))
        ttk.Combobox(s,textvariable=self.profile_var,values=["Rápido (416)","Equilibrado (640)","Detalle (960)"],state="readonly").pack(fill="x")
        ttk.Combobox(s,textvariable=self.infer_device,values=["auto","cpu","0"],state="readonly").pack(fill="x",pady=3)
        self.fps_var=tk.StringVar(value="Inferencia: —")
        ttk.Label(s,textvariable=self.fps_var,style="Hint.TLabel").pack(anchor="w")
        ttk.Separator(s).pack(fill="x",pady=7)
        self.hint(s,var=self.count_status)
        self.breakdown=tk.StringVar(value="")
        ttk.Label(s,textvariable=self.breakdown,wraplength=300,justify="left").pack(anchor="w")
        self.count_canvas.bind("<Button-1>",self.line_click)
        self.change_mode()

    def make_storage(self):
        s=self.storage_tab
        self.heading(s,"Gestión de almacenamiento")
        self.storage_info=tk.StringVar()
        ttk.Label(s,textvariable=self.storage_info,style="Header.TLabel",justify="left").pack(anchor="w",pady=10)
        self.button(s,"Actualizar espacio",self.refresh_storage)
        ttk.Separator(s).pack(fill="x",pady=12)
        ttk.Label(s,text="Limpieza de archivos derivados",style="Header.TLabel").pack(anchor="w")
        self.clean_old=tk.BooleanVar(value=False); self.clean_last=tk.BooleanVar(value=False)
        ttk.Checkbutton(s,text="Eliminar también entrenamientos antiguos (excepto modelo activo)",variable=self.clean_old).pack(anchor="w",pady=5)
        ttk.Checkbutton(s,text="Eliminar last.pt cuando no sea el peso activo (impide reanudar ese entrenamiento)",variable=self.clean_last).pack(anchor="w",pady=5)
        self.button(s,"Ver espacio liberable y limpiar",self.clean_storage,True)
        ttk.Separator(s).pack(fill="x",pady=12)
        ttk.Label(s,text="Copias de seguridad y transporte",style="Header.TLabel").pack(anchor="w")
        self.button(s,"Respaldar muestras y etiquetas en ZIP",lambda:self.backup(False))
        self.button(s,"Archivar muestras y liberar originales",self.archive_originals)
        self.button(s,"Restaurar muestras desde un respaldo",self.restore_originals)
        self.button(s,"Exportar modelo activo para otra computadora",lambda:self.backup(True))
        ttk.Label(s,text="Las imágenes originales, etiquetas, historial y peso activo no se eliminan con la limpieza.",wraplength=900).pack(anchor="w",pady=12)

    def refresh_storage(self):
        if not hasattr(self,"storage_info"): return
        raw=storage.size(DATA/"samples"); models=storage.size(DATA/"models")
        derived=sum(storage.size(p) for p in storage.cleanup_candidates())
        meta=current_model(); active=storage.size(DATA/meta["weights"]) if meta else 0
        self.storage_info.set(f"Muestras originales   {raw/1048576:.1f} MB\nModelos y entrenamientos   {models/1048576:.1f} MB\nCopias temporales liberables   {derived/1048576:.1f} MB\nPeso activo   {active/1048576:.1f} MB")

    def clean_storage(self):
        if self.training or self.cloud_busy or self.active: return messagebox.showinfo("Limpieza","Finaliza el entrenamiento o conteo primero.")
        old,last=self.clean_old.get(),self.clean_last.get()
        paths=storage.cleanup_candidates(old,last)
        if not paths: return messagebox.showinfo("Limpieza","No hay archivos derivados eliminables con estas opciones.")
        n=sum(storage.size(p) for p in paths)
        if not messagebox.askyesno("Confirmar limpieza",f"Se eliminarán {len(paths)} elementos ({n/1048576:.1f} MB). Los datos fuente y el modelo activo se conservan. ¿Continuar?"): return
        try: freed=storage.cleanup(old,last); messagebox.showinfo("Limpieza",f"{freed/1048576:.1f} MB liberados.")
        except Exception as exc: messagebox.showerror("Limpieza",str(exc))
        self.refresh_storage()

    def backup(self,model):
        if self.training or self.cloud_busy: return messagebox.showinfo("Respaldo","Espera a que finalice el entrenamiento.")
        filename=filedialog.asksaveasfilename(defaultextension=".zip",filetypes=[("ZIP","*.zip")],initialfile="modelo_vision.zip" if model else "muestras_vision.zip")
        if filename:
            try:
                (storage.export_model if model else storage.backup_samples)(filename)
                messagebox.showinfo("Respaldo","ZIP creado y verificado.")
            except Exception as e: messagebox.showerror("Respaldo",str(e))

    def archive_originals(self):
        if self.training or self.cloud_busy or self.active: return messagebox.showinfo("Archivo","Detén el entrenamiento o conteo.")
        if not current_model(): return messagebox.showinfo("Archivo","Entrena un modelo válido antes de liberar las muestras.")
        if not messagebox.askyesno("Archivo de muestras","Se creará y verificará un ZIP antes de eliminar las fotos y anotaciones originales. El modelo activo seguirá contando, pero para reentrenar tendrás que restaurar las muestras. ¿Continuar?"): return
        filename=filedialog.asksaveasfilename(defaultextension=".zip",filetypes=[("ZIP","*.zip")],initialfile="muestras_archivadas_vision.zip")
        if not filename: return
        try:
            n=storage.archive_and_release(filename)
            messagebox.showinfo("Archivo",f"Respaldo verificado y {n/1048576:.1f} MB liberados. Conserva el ZIP.")
        except Exception as exc: messagebox.showerror("Archivo",str(exc))
        self.refresh_labels(); self.refresh_storage()

    def restore_originals(self):
        if self.training or self.cloud_busy or self.active: return messagebox.showinfo("Restaurar","Detén el entrenamiento o conteo.")
        filename=filedialog.askopenfilename(filetypes=[("ZIP","*.zip")])
        if filename:
            try:
                n=storage.restore_samples(filename); messagebox.showinfo("Restaurar",f"{n} pares de archivos disponibles; no se sobrescribieron diferencias.")
            except Exception as e: messagebox.showerror("Restaurar",str(e))
        self.refresh_labels(); self.refresh_storage()

    def refresh_metrics(self):
        meta=current_model()
        if not meta:
            self.metrics_var.set("Aún no hay modelo activo."); self.train_source.set("Sin pesos activos. Usa el modelo base."); return
        m=meta.get("metrics",{})
        self.train_source.set(f"Activo: {meta.get('architecture','personalizado')} · {len(meta['labels'])} clases. Si continúas, el selector de modelo base se ignora.")
        names={"metrics/precision(B)":"Precisión","metrics/recall(B)":"Recall","metrics/mAP50(B)":"mAP50","metrics/mAP50-95(B)":"mAP50–95"}
        values=[f"{name}: {m[k]:.1%}" for k,name in names.items() if k in m]
        origin="validación de best.pt" if meta.get("metrics_source")=="best_validation" else "métricas reportadas por entrenamiento"
        duration=f" · {meta['seconds']/60:.1f} min" if "seconds" in meta else ""
        self.metrics_var.set(f"Modelo activo · {origin}{duration} · "+("  |  ".join(values) if values else "Sin métricas guardadas."))

    def open_gallery(self):
        if self.sample_label or self.training or self.cloud_busy: return messagebox.showinfo("Muestras","Finaliza la sesión o entrenamiento primero.")
        from gallery import Gallery
        Gallery(self.root,self.refresh_labels)

    def make_history(self):
        top=ttk.Frame(self.history_tab); top.pack(fill="x",pady=8)
        ttk.Label(top,text="Registro de conteos",style="Header.TLabel").pack(side="left")
        ttk.Button(top,text="Actualizar",command=self.refresh_history).pack(side="right")
        ttk.Button(top,text="Exportar CSV",command=self.export_csv).pack(side="right",padx=8)
        cols=("fecha","modo","objeto","cantidad","sesion","id","direccion")
        self.table=ttk.Treeview(self.history_tab,columns=cols,show="headings")
        titles=("Fecha y hora","Modalidad","Objeto","Cantidad","Sesión","ID","Dirección")
        for c,t,w in zip(cols,titles,[190,95,180,80,160,60,80]):
            self.table.heading(c,text=t); self.table.column(c,width=w,anchor="w")
        sb=ttk.Scrollbar(self.history_tab,orient="vertical",command=self.table.yview)
        self.table.configure(yscrollcommand=sb.set); sb.pack(side="right",fill="y"); self.table.pack(fill="both",expand=True)
        ttk.Label(self.history_tab,text="Últimos 500 registros. La exportación incluye todo el historial guardado.",style="Hint.TLabel").pack(anchor="w",pady=5)

    def connect(self):
        self.disconnect()
        try: index=int(self.camera_index.get())
        except ValueError: return messagebox.showerror("Cámara","Introduce un índice entero: 0, 1, 2...")
        self.cap=cv2.VideoCapture(index,cv2.CAP_DSHOW) if sys.platform=="win32" else cv2.VideoCapture(index)
        if not self.cap.isOpened():
            self.cap.release(); self.cap=cv2.VideoCapture(index)
        if not self.cap.isOpened():
            self.disconnect(); return messagebox.showerror("Cámara","No se pudo abrir la cámara. Revisa permisos, conexión e índice.")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,1280); self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT,720)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE,1)
        self.status.set(f"Cámara {index} conectada.")

    def disconnect(self):
        self.stop_count(); self.stop_samples()
        if self.cap: self.cap.release()
        self.cap=None; self.frame=None
        self.status.set("Cámara desconectada.")
        for cv in (self.sample_canvas,self.count_canvas):
            cv.delete("all"); cv.create_text(25,25,anchor="nw",text="Conecta una cámara para comenzar.",fill="white",font=("Segoe UI",15))

    def register(self):
        if self.cloud_busy: return messagebox.showinfo("Muestras","Espera a que termine la operación de nube.")
        if self.sample_label:
            return messagebox.showinfo("Muestras","Termina la sesión actual primero.")
        try:
            obj=add_label(self.label_var.get()); self.label_var.set(obj["name"])
            self.refresh_labels(); self.update_sample_label()
        except Exception as e: messagebox.showerror("Etiqueta",str(e))

    def update_sample_label(self):
        obj=next((x for x in labels() if x["name"]==self.label_var.get()),None)
        self.sample_total.set(f"{len(samples(obj['id'])) if obj else 0} muestras guardadas")

    def refresh_labels(self):
        items=labels(); self.label_combo["values"]=[x["name"] for x in items]; self.extra_combo["values"]=[x["name"] for x in items]
        meta=current_model(); trained={x["id"] for x in meta["labels"]} if meta else set()
        prev={k:v.get() for k,v in self.class_vars.items()}
        for child in self.class_frame.winfo_children(): child.destroy()
        self.class_vars={}
        for obj in items:
            ok=obj["id"] in trained
            v=tk.BooleanVar(value=prev.get(obj["id"],ok) and ok)
            self.class_vars[obj["id"]]=v
            ttk.Checkbutton(self.class_frame,text=obj["name"]+("" if ok else " (sin entrenar)"),
                            variable=v,state="normal" if ok else "disabled").pack(anchor="w",pady=2)
        self.model_state.set(f"{len(trained)} etiquetas entrenadas de {len(items)} registradas.")
        self.update_sample_label()

    def select_all(self):
        meta=current_model()
        trained={x["id"] for x in meta["labels"]} if meta else set()
        for k,var in self.class_vars.items(): var.set(k in trained)

    def begin_samples(self):
        if self.sample_label: return messagebox.showinfo("Muestras","Ya hay una sesión de muestras en curso.")
        if self.training or self.cloud_busy: return messagebox.showinfo("Muestras","Espera a que termine el entrenamiento.")
        if self.frame is None: return messagebox.showinfo("Muestras","Conecta una cámara.")
        try:
            target=int(self.target_var.get()); sec=int(self.seconds_var.get())
            if not 1<=target<=500 or not 1<=sec<=30: raise ValueError("Capturas: 1–500. Segundos: 1–30.")
            obj=add_label(self.label_var.get())
            burst=int(self.burst_var.get()); interval=float(self.interval_var.get())
            if not 2<=burst<=20 or not .25<=interval<=10: raise ValueError("Ráfaga: 2–20 fotos, intervalo 0.25–10 s.")
        except Exception as e: return messagebox.showerror("Muestras",str(e))
        self.label_var.set(obj["name"]); self.sample_label=obj
        self.session_target=target; self.capture_seconds=sec; self.sample_saved=0
        self.sample_progress.set(f"0/{target}")
        self.burst_limit=burst; self.burst_interval=interval; self.burst_mode=self.capture_var.get()=="Ráfaga asistida"
        self.extra_var.set(obj["name"])
        self.pose_index=len(samples(obj["id"])); self.primary_sample_count=self.pose_index
        self.refresh_labels(); self.label_combo.configure(state="disabled"); self.next_sample()

    def next_sample(self):
        self.freeze=None; self.rect=None; self.start_drag=None; self.extra_boxes=[]
        self.pending=[]; self.reviewing=False; self.burst_tracker=None
        self.group=uuid.uuid4().hex
        self.extra_var.set(self.sample_label["name"])
        self.deadline=time.monotonic()+self.capture_seconds
        self.accept_btn.configure(text="Iniciar ráfaga" if self.burst_mode else "Guardar foto")
        self.sample_status.set(f"{self.sample_saved}/{self.session_target} · {POSES[self.pose_index%len(POSES)]}")

    def stop_samples(self):
        if self.sample_label: self.sample_status.set(f"Sesión terminada: {self.sample_saved} muestras guardadas. Las no revisadas se descartan.")
        self.sample_label=None; self.deadline=None; self.freeze=None; self.rect=None; self.start_drag=None
        self.burst_tracker=None; self.pending=[]; self.reviewing=False; self.extra_boxes=[]
        if hasattr(self,"label_combo"): self.label_combo.configure(state="normal")
        if hasattr(self,"accept_btn"): self.accept_btn.configure(text="Guardar / continuar")

    def retry_sample(self):
        if self.sample_label and self.freeze is not None and not self.reviewing: self.next_sample()

    def add_box(self):
        if not self.sample_label or self.burst_mode or self.freeze is None or not self.rect:
            return messagebox.showinfo("Anotación","Disponible durante una captura manual. Dibuja primero un recuadro.")
        try:
            self.extra_boxes.append(self.make_annotation(self.rect))
            self.rect=None
        except Exception as e: messagebox.showerror("Anotación",str(e))

    def make_annotation(self,rect):
        obj=next((x for x in labels() if x["name"]==self.extra_var.get()),None)
        if not obj: raise ValueError("Selecciona la etiqueta del recuadro.")
        h,w=self.freeze.shape[:2]
        return {"label_id":obj["id"],"box":yolo_box(rect,w,h)}

    def persist_frame(self,objects):
        if not objects: raise ValueError("Dibuja por lo menos un recuadro.")
        ok,enc=cv2.imencode(".jpg",self.freeze,[cv2.IMWRITE_JPEG_QUALITY,92])
        if not ok: raise RuntimeError("No se pudo guardar la imagen.")
        save_sample(objects[0]["label_id"],enc.tobytes(),objects[0]["box"],POSES[self.pose_index%len(POSES)],group=self.group,objects=objects)
        self.sample_saved+=1
        self.sample_progress.set(f"{self.sample_saved}/{self.session_target}")
        if any(o["label_id"]==self.sample_label["id"] for o in objects): self.primary_sample_count+=1
        self.sample_total.set(f"{self.primary_sample_count} muestras guardadas")

    def accept_sample(self):
        if self.freeze is None or not self.sample_label:
            return messagebox.showinfo("Anotación","Espera la captura y dibuja un recuadro.")
        try:
            if self.reviewing:
                if not self.rect: raise ValueError("Recuadro requerido.")
                h,w=self.freeze.shape[:2]
                self.persist_frame([{"label_id":self.sample_label["id"],"box":yolo_box(self.rect,w,h)}])
                self.review_next(); return
            if self.burst_mode:
                if not self.rect: raise ValueError("Dibuja el recuadro inicial.")
                self.burst_tracker=TemplateFollow(self.freeze,self.rect)
                self.pending=[(self.freeze.copy(),self.burst_tracker.box,1.)]
                self.freeze=None; self.rect=None; self.burst_due=time.monotonic()+self.burst_interval
                self.burst_last=time.monotonic(); self.accept_btn.configure(text="Capturando…")
                self.sample_status.set("Mueve el objeto suavemente. La ráfaga se detiene si pierde el seguimiento.")
                return
            objects=list(self.extra_boxes)
            if self.rect: objects.append(self.make_annotation(self.rect))
            self.persist_frame(objects); self.finish_pose()
        except Exception as e: messagebox.showerror("Muestra",str(e))

    def finish_pose(self):
        self.pose_index+=1
        if self.sample_saved>=self.session_target: self.stop_samples()
        else: self.next_sample()

    def begin_review(self):
        self.burst_tracker=None; self.reviewing=True; self.review_total=len(self.pending); self.review_num=0
        self.accept_btn.configure(text="Aceptar y siguiente")
        self.review_next()

    def review_next(self):
        if not self.pending or self.sample_saved>=self.session_target:
            self.finish_pose(); return
        self.freeze,self.rect,score=self.pending.pop(0); self.review_num+=1
        self.sample_status.set(f"Revisión {self.review_num}/{self.review_total} · similitud {score:.0%}. Corrige el recuadro si es necesario.")
    
    def discard_capture(self):
        if self.reviewing: self.review_next()
        elif self.burst_tracker: self.begin_review()
        elif self.sample_label and self.freeze is not None: self.next_sample()

    def burst_tick(self,frame):
        result=self.burst_tracker.update(frame)
        if result is None:
            if time.monotonic()-self.burst_last>.8: self.begin_review()
            return None
        box,score=result; self.burst_last=time.monotonic()
        if time.monotonic()>=self.burst_due:
            self.pending.append((frame.copy(),box,score))
            self.burst_due=time.monotonic()+self.burst_interval
            if len(self.pending)>=min(self.burst_limit,self.session_target-self.sample_saved):
                self.begin_review()
        return box

    def point(self,event,clamp=False):
        if self.render_geo is None: return None
        x0,y0,s,w,h=self.render_geo
        x=(event.x-x0)/s; y=(event.y-y0)/s
        if not clamp and not (0<=x<=w and 0<=y<=h): return None
        return (int(max(0,min(w-1,x))),int(max(0,min(h-1,y))))

    def drag_start(self,e):
        if self.freeze is None: return
        p=self.point(e)
        if p: self.start_drag=p; self.rect=(*p,*p)

    def drag_move(self,e):
        if self.start_drag is not None and self.freeze is not None:
            p=self.point(e,clamp=True)
            if p: self.rect=(*self.start_drag,*p)

    def drag_end(self,e):
        self.drag_move(e); self.start_drag=None

    def start_training(self):
        if self.training or self.cloud_busy: return messagebox.showinfo("Entrenamiento","Ya hay un proceso en curso.")
        if self.sample_label: return messagebox.showinfo("Entrenamiento","Termina la sesión de muestras antes de entrenar.")
        try: settings=self.training_settings()
        except Exception as exc: return messagebox.showerror("Configuración",str(exc))
        eligible=[x for x in labels() if len(samples(x["id"]))>=MIN_SAMPLES]
        if not eligible: return messagebox.showinfo("Entrenamiento",f"Necesitas {MIN_SAMPLES} imágenes por clase como mínimo.")
        meta=current_model()
        if meta:
            missing={x["name"] for x in meta["labels"]}-{x["name"] for x in eligible}
            if missing: return messagebox.showinfo("Entrenamiento","Restaura muestras de clases anteriores: "+", ".join(sorted(missing)))
        if settings["use_active"] and not meta: return messagebox.showinfo("Entrenamiento","No existe un modelo activo; desmarca la continuación.")
        msg="Entrenamiento a partir de "+("los pesos activos" if settings["use_active"] else settings["base_model"])+".\nClases: "+", ".join(x["name"] for x in eligible)
        if settings["use_active"] and len(eligible)>len(meta["labels"]): msg+="\nSe añadieron clases: YOLO adapta su cabeza de detección."
        msg+="\n¿Continuar?"
        if not messagebox.askyesno("Entrenamiento",msg): return
        self.stop_count()
        if self.retired_worker is not None and self.retired_worker.thread.is_alive():
            return messagebox.showinfo("Entrenamiento","Espera unos segundos al cierre de la detección anterior.")
        self.train_log.delete("1.0","end")
        try:
            self.training=subprocess.Popen([sys.executable,"-u",str(ROOT/"train.py"),"--config",json.dumps(settings)],
                cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding="utf-8",errors="replace",
                env={**os.environ,"PYTHONIOENCODING":"utf-8"})
        except Exception as e: return messagebox.showerror("Entrenamiento",str(e))
        self.train_status.set("Entrenamiento local en curso…")
        process=self.training
        def reader():
            for line in process.stdout: self.logs.put(("log",line))
            self.logs.put(("done",process.wait()))
        threading.Thread(target=reader,daemon=True).start()

    def handle_logs(self):
        for _ in range(100):
            try: typ,value=self.logs.get_nowait()
            except queue.Empty: break
            if typ=="log":
                self.train_log.insert("end",value)
                self.train_log.see("end")
                if int(self.train_log.index("end-1c").split(".")[0])>1500: self.train_log.delete("1.0","501.0")
            elif typ=="cloud_done":
                self.cloud_busy=False
                operation,msg=value; self.cloud_status.set(msg)
                if operation=="import":
                    self.use_active.set(True); self.refresh_labels(); self.refresh_metrics(); self.refresh_storage()
                messagebox.showinfo("Nube",msg)
            elif typ=="cloud_error":
                self.cloud_busy=False; self.cloud_status.set("Error: "+value)
                messagebox.showerror("Nube",value)
            elif typ=="done":
                self.training=None
                self.train_status.set("Modelo listo para contar." if value==0 else "El entrenamiento falló. Revisa el registro.")
                self.refresh_labels(); self.refresh_metrics()
                if value==0: self.use_active.set(True)
                if value==0 and self.auto_cleanup.get():
                    try:
                        freed=storage.cleanup()
                        self.train_status.set(f"Modelo listo. {freed/1048576:.1f} MB de copias temporales liberados.")
                    except Exception as exc: self.train_status.set(f"Modelo listo; limpieza incompleta: {exc}")
                self.refresh_storage()

    def change_mode(self):
        if self.active: self.stop_count()
        self.drawing_line=False
        if self.mode_var.get()=="linea":
            self.line_controls.pack(fill="x",before=self.perf_label) if hasattr(self,"perf_label") else None
            if hasattr(self,"snapshot_btn"): self.snapshot_btn.state(["disabled"])
        else:
            self.line_controls.pack_forget()
            if hasattr(self,"snapshot_btn"): self.snapshot_btn.state(["!disabled"])

    def prepare_line(self):
        if self.active: return messagebox.showinfo("Línea","Detén la sesión antes de cambiar la línea.")
        if self.frame is None: return messagebox.showinfo("Línea","Conecta una cámara.")
        self.drawing_line=True; self.line_points=[]
        self.count_status.set("Haz clic en los dos extremos de la línea sobre la imagen.")

    def line_click(self,e):
        if not self.drawing_line or self.active or self.frame is None: return
        p=self.point(e)
        if p is None: return
        self.line_points.append(p)
        if len(self.line_points)==2:
            h,w=self.frame.shape[:2]
            if ((p[0]-self.line_points[0][0])**2+(p[1]-self.line_points[0][1])**2)**.5<20:
                self.line_points=[]; return
            self.line_norm=[(x/w,y/h) for x,y in self.line_points]; self.drawing_line=False
            self.count_status.set("Línea configurada. Elige dirección e inicia el conteo.")

    def line_pixels(self,frame):
        h,w=frame.shape[:2]
        return tuple((int(x*w),int(y*h)) for x,y in self.line_norm)

    def start_count(self):
        if self.active: return
        if self.training or self.cloud_busy: return messagebox.showinfo("Conteo","Espera a que finalice el entrenamiento.")
        if self.frame is None: return messagebox.showinfo("Conteo","Conecta una cámara.")
        meta=current_model()
        if not meta: return messagebox.showinfo("Conteo","Primero entrena un modelo con tus muestras.")
        chosen=[(i,obj) for i,obj in enumerate(meta["labels"]) if self.class_vars.get(obj["id"]) and self.class_vars[obj["id"]].get()]
        if not chosen: return messagebox.showinfo("Conteo","Selecciona al menos un objeto entrenado.")
        self.selected=[i for i,_ in chosen]; self.names={i:obj["name"] for i,obj in chosen}
        self.count_mode=self.mode_var.get()
        self.count_status.set("Cargando el modelo…")
        if self.retired_worker is not None and self.retired_worker.thread.is_alive():
            return messagebox.showinfo("Conteo","Espera unos segundos a que termine la sesión anterior.")
        try:
            size=int(self.profile_var.get().split("(")[1].split(")")[0])
            if self.count_mode=="linea":
                deadband=int(self.deadband_var.get()); confirm=int(self.confirm_var.get())
                if not 2<=deadband<=100 or not 1<=confirm<=8: raise ValueError("Zona muerta: 2–100 px; frames estables: 1–8.")
                self.counter=LineCounter(*self.line_pixels(self.frame),self.direction_var.get(),deadband=deadband,confirm=confirm,max_gap=float(self.gap_var.get()))
            else: self.counter=None
            self.accept_conf=float(self.conf_var.get())
            self.worker=Inference(str(DATA/meta["weights"]),self.count_mode,
                dict(conf=min(.1,self.accept_conf) if self.count_mode=="linea" else self.accept_conf,classes=self.selected,imgsz=size,verbose=False,device=self.infer_device.get()),
                self.tracker_var.get())
        except Exception as e:
            self.count_status.set("No se inició el conteo."); return messagebox.showerror("Modelo",str(e))
        self.session=uuid.uuid4().hex; self.last_counts=Counter(); self.active=True
        self.has_prediction=False; self.drawing_line=False; self.processed_frame=None; self.last_stamp=None
        self.count_status.set("Cargando el modelo. Los ajustes se aplican al iniciar una sesión.")
        self.set_totals(Counter())

    def stop_count(self):
        if self.active: self.count_status.set("Sesión finalizada. Los registros se conservan.")
        if self.worker:
            self.worker.stop(); self.retired_worker=self.worker; self.worker=None
        self.active=False; self.model=None; self.counter=None
        self.has_prediction=False; self.processed_frame=None; self.last_stamp=None

    def set_totals(self,counts):
        self.count_summary.set(f"{sum(counts.values())} objetos")
        self.breakdown.set("\n".join(f"{name}: {counts[name]}" for name in self.names.values()))

    def snapshot(self):
        if not self.active or self.count_mode!="muestral" or not self.has_prediction or self.last_stamp is None or time.monotonic()-self.last_stamp>3:
            return messagebox.showinfo("Conteo","Inicia la detección muestral y espera el primer resultado.")
        try:
            log_counts(uuid.uuid4().hex,"Muestral",[(name,self.last_counts[name],None,None) for name in self.names.values()])
            self.count_status.set("Medición guardada. Cada pulsación registra una nueva medición independiente.")
        except Exception as e: messagebox.showerror("Historial",str(e))

    def process_inference(self,frame,stamp,rows,elapsed):
        line=self.count_mode=="linea"
        out=frame.copy(); counts=Counter(); tags=[]; events=[]
        if rows:
            for box,cls,conf,tid in rows:
                name=self.names.get(cls)
                if name is None or conf<self.accept_conf: continue
                x1,y1,x2,y2=map(int,box); p=((x1+x2)//2,(y1+y2)//2)
                counts[name]+=1
                color=(80,200,95)
                if line and tid is not None:
                    event=self.counter.update(tid,p,name,timestamp=stamp,confidence=conf)
                    if event:
                        label,direction=event
                        events.append((label,1,tid,direction))
                    if tid in self.counter.counted: color=(70,170,230)
                cv2.rectangle(out,(x1,y1),(x2,y2),color,2)
                cv2.circle(out,p,4,color,-1)
                tag=f"{name} {conf:.0%}"+(f"  ID {tid}" if tid is not None else "")
                tags.append((x1,y1,tag,color))
        if events: log_counts(self.session,"Linea",events)
        if tags:
            image=Image.fromarray(cv2.cvtColor(out,cv2.COLOR_BGR2RGB))
            draw=ImageDraw.Draw(image)
            try: font=ImageFont.truetype("arial.ttf",20)
            except OSError: font=ImageFont.load_default(size=18)
            for x,y,tag,color in tags:
                y=max(0,y-26)
                x=max(0,x)
                bounds=draw.textbbox((x,y),tag,font=font)
                draw.rectangle((x,y,min(image.width,bounds[2]+6),bounds[3]+4),fill=(20,40,45))
                draw.text((x+3,y),tag,font=font,fill=tuple(reversed(color)))
            out=cv2.cvtColor(np.array(image),cv2.COLOR_RGB2BGR)
        self.last_counts=counts; self.has_prediction=True
        self.count_status.set("Sesión activa. Verde: detección; naranja: cruce contado." if line else "Sesión activa. Guarda una medición cuando quieras.")
        self.fps_var.set(f"Capacidad estimada: {1/max(.001,elapsed):.1f} FPS · {elapsed*1000:.0f} ms")
        self.last_stamp=stamp
        self.set_totals(self.counter.totals if line else counts)
        return out

    def draw_line(self,frame):
        a,b=self.line_pixels(frame)
        cv2.line(frame,a,b,(50,90,255),3,cv2.LINE_AA)
        dx=b[0]-a[0]; dy=b[1]-a[1]; norm=max(1,(dx*dx+dy*dy)**.5)
        try: band=self.counter.deadband if self.counter else int(self.deadband_var.get())
        except ValueError: band=12
        band=max(2,min(100,band))
        for sign in (-1,1):
            ox=int(-dy/norm*band*sign); oy=int(dx/norm*band*sign)
            cv2.line(frame,(a[0]+ox,a[1]+oy),(b[0]+ox,b[1]+oy),(105,145,200),1,cv2.LINE_AA)
        mx=(a[0]+b[0])/2; my=(a[1]+b[1])/2
        for sign in (1,-1):
            x=int(mx-sign*dy/norm*33); y=int(my+sign*dx/norm*33)
            cv2.putText(frame,"+" if sign==1 else "-",(x,y),cv2.FONT_HERSHEY_SIMPLEX,1,(255,255,255),2)
        if self.drawing_line and self.line_points: cv2.circle(frame,self.line_points[0],8,(0,255,255),-1)

    def render(self,canvas,frame,overlay=None):
        h,w=frame.shape[:2]; cw=max(2,canvas.winfo_width()); ch=max(2,canvas.winfo_height())
        scale=min(cw/w,ch/h); sw=max(1,int(w*scale)); sh=max(1,int(h*scale))
        x0=(cw-sw)//2; y0=(ch-sh)//2
        self.render_geo=(x0,y0,scale,w,h)
        img=Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)).resize((sw,sh),Image.Resampling.BILINEAR)
        self.photo=ImageTk.PhotoImage(img)
        canvas.delete("all"); canvas.create_image(x0,y0,anchor="nw",image=self.photo)
        if overlay:
            canvas.create_rectangle(x0+8,y0+8,x0+sw-8,y0+52,fill="#16373b",outline="")
            canvas.create_text(x0+20,y0+30,anchor="w",text=overlay,font=("Segoe UI",15,"bold"),fill="white")

    def tick(self):
        if self.closing: return
        self.handle_logs()
        try:
            tab=self.tabs.index(self.tabs.select())
            if self.cap is not None and tab in (0,1):
                if self.freeze is None or tab!=0:
                    ok,frame=self.cap.read()
                    if not ok:
                        self.disconnect(); self.status.set("Se perdió la señal de la cámara. Vuelve a conectar.")
                    else: self.frame=frame; self.camera_stamp=time.monotonic()
                if self.frame is not None:
                    if tab==0:
                        overlay=None
                        if self.deadline is not None:
                            remaining=self.deadline-time.monotonic()
                            if remaining<=0:
                                self.freeze=self.frame.copy(); self.deadline=None
                                self.sample_status.set("Dibuja el recuadro ajustado al objeto. Luego pulsa el botón de continuar.")
                            else: overlay=f"Captura en {int(remaining)+1} s · {POSES[self.pose_index%len(POSES)]}"
                        live_box=self.burst_tick(self.frame) if self.burst_tracker else None
                        frame=(self.freeze if self.freeze is not None else self.frame).copy()
                        if self.burst_tracker:
                            overlay=f"Ráfaga · {len(self.pending)}/{min(self.burst_limit,self.session_target-self.sample_saved)}"
                            if live_box:
                                x,y,X,Y=live_box; cv2.rectangle(frame,(x,y),(X,Y),(70,235,135),2)
                        if self.freeze is not None:
                            overlay=f"Revisar foto {self.review_num}/{self.review_total}" if self.reviewing else "Dibuja el recuadro del objeto"
                            h,w=frame.shape[:2]
                            for obj in self.extra_boxes:
                                cx,cy,bw,bh=obj["box"]
                                cv2.rectangle(frame,(int((cx-bw/2)*w),int((cy-bh/2)*h)),(int((cx+bw/2)*w),int((cy+bh/2)*h)),(255,180,60),2)
                            if self.rect:
                                x1,y1,x2,y2=self.rect; cv2.rectangle(frame,(min(x1,x2),min(y1,y2)),(max(x1,x2),max(y1,y2)),(70,235,135),2)
                        self.render(self.sample_canvas,frame,overlay)
                    elif tab==1:
                        if self.active and self.worker:
                            self.worker.offer(self.frame,self.camera_stamp)
                            try: result=self.worker.output.get_nowait()
                            except queue.Empty: result=None
                            if result:
                                if result[0]=="error":
                                    self.stop_count(); self.count_status.set("Error: "+result[1])
                                else:
                                    _,raw,stamp,rows,elapsed=result
                                    self.processed_frame=self.process_inference(raw,stamp,rows,elapsed)
                            frame=(self.processed_frame if self.processed_frame is not None else self.frame).copy()
                        else: frame=self.frame.copy()
                        if (self.count_mode if self.active else self.mode_var.get())=="linea": self.draw_line(frame)
                        self.render(self.count_canvas,frame)
        except Exception as e:
            self.stop_count(); self.stop_samples()
            self.status.set(f"Error: {e}")
        self.root.after(25,self.tick)

    def on_tab(self,_event=None):
        tab=self.tabs.index(self.tabs.select())
        if tab!=0: self.stop_samples()
        if tab!=1: self.stop_count()
        if tab==2: self.refresh_history()
        if tab==3: self.refresh_metrics()
        if tab==4: self.refresh_storage()

    def refresh_history(self):
        self.table.delete(*self.table.get_children())
        for row in history():
            date,mode,name,n,session,tid,direction=row
            self.table.insert("", "end", values=(date,mode,name,n,session[:12],tid if tid is not None else "",direction or ""))

    def export_csv(self):
        path=filedialog.asksaveasfilename(defaultextension=".csv",filetypes=[("CSV","*.csv")],initialfile="conteos_vision.csv")
        if path:
            try: export_history(path); messagebox.showinfo("Exportación","Historial exportado correctamente.")
            except Exception as e: messagebox.showerror("Exportación",str(e))

    def close(self):
        if self.cloud_busy: return messagebox.showinfo("Nube","Espera a que termine la operación de archivo.")
        if self.training and not messagebox.askyesno("Salir","Hay un entrenamiento en curso. ¿Interrumpirlo y cerrar?"): return
        self.closing=True
        if self.training: self.training.terminate()
        if self.worker: self.worker.stop()
        if self.cap: self.cap.release()
        self.root.destroy()

if __name__=="__main__":
    root=tk.Tk()
    App(root)
    root.mainloop()
