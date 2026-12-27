"""Shared local / cloud training parameters. Heavy dependencies are imported lazily."""
from pathlib import Path
import math, time

PROFILES = {
    "Rápido": dict(epochs=25,imgsz=416,batch=-1,patience=8,workers=2,cache="auto",amp=True,freeze=0,final_val=False),
    "Equilibrado": dict(epochs=50,imgsz=640,batch=-1,patience=10,workers=2,cache="auto",amp=True,freeze=0,final_val=False),
    "Detalle": dict(epochs=100,imgsz=960,batch=-1,patience=15,workers=2,cache="auto",amp=True,freeze=0,final_val=True),
}

def validate_options(settings):
    required={"epochs","imgsz","batch","patience","workers","cache","amp","freeze","final_val","device","base_model","use_active"}
    if not required.issubset(settings): raise ValueError("Configuración incompleta.")
    if type(settings["epochs"]) is not int or not 1<=settings["epochs"]<=500: raise ValueError("Épocas: 1 a 500.")
    if settings["imgsz"] not in (320,416,640,960): raise ValueError("Resolución no admitida.")
    if settings["batch"] not in (-1,2,4,8,16,32): raise ValueError("Lote no admitido.")
    if type(settings["patience"]) is not int or not 1<=settings["patience"]<=100: raise ValueError("Paciencia: 1–100 épocas.")
    if settings["workers"] not in (0,2,4,8): raise ValueError("Workers: 0, 2, 4 u 8.")
    if settings["cache"] not in ("auto","ram","disk","off"): raise ValueError("Caché inválida.")
    if settings["freeze"] not in (0,10): raise ValueError("Capas congeladas: 0 o 10.")
    if settings["device"] not in ("auto","cpu","0"): raise ValueError("Dispositivo inválido.")
    if settings["base_model"] not in ("yolo11n.pt","yolo11s.pt"): raise ValueError("Modelo base inválido.")
    for key in ("amp","final_val","use_active"):
        if type(settings[key]) is not bool: raise ValueError("Opción lógica inválida: "+key)
    return settings

def choose_cache(requested, imgsz, count, available_memory):
    if requested=="auto":
        # Conservative estimate of decoded images and overhead; avoid RAM pressure.
        estimated=count*imgsz*imgsz*3*1.7
        return "ram" if available_memory and estimated<=available_memory*.30 else False
    return False if requested=="off" else requested

def normalized_names(names):
    if isinstance(names,dict): return [str(names[k]) for k in sorted(names,key=int)]
    return [str(x) for x in names]

def fit_model(weights, dataset_yaml, run_dir, settings, labels, *, cloud=False):
    import torch, ultralytics
    from ultralytics import YOLO
    validate_options(settings)
    if cloud:
        if not torch.cuda.is_available(): raise RuntimeError("Activa un acelerador GPU en el entorno de Colab antes de entrenar.")
        device="0"
    else:
        device=("0" if torch.cuda.is_available() else "cpu") if settings["device"]=="auto" else settings["device"]
        if device=="0" and not torch.cuda.is_available(): raise RuntimeError("GPU no accesible. Instala PyTorch con CUDA o selecciona CPU.")
    count=sum(1 for p in (Path(dataset_yaml).parent/"images").rglob("*.jpg"))
    try:
        import psutil
        available=psutil.virtual_memory().available
    except Exception: available=0
    cache=choose_cache(settings["cache"],settings["imgsz"],count,available)
    batch=settings["batch"] if settings["batch"]!=-1 or device=="0" else 8
    amp=settings["amp"] and device=="0"
    model=YOLO(str(weights))
    finetune=bool(settings["use_active"])
    # Reuse checkpoint parameters, never start from scratch. New class count may rebuild detection layers.
    expected=[x["name"] for x in labels]
    if finetune:
        old=normalized_names(model.names)
        if old!=expected[:len(old)]: raise ValueError("El orden de clases del peso anterior no coincide con el dataset.")
        if len(old)!=len(expected): print("Clases nuevas: YOLO adaptará la cabeza de detección; capas compatibles conservan sus pesos.",flush=True)
    print("GPU:",torch.cuda.get_device_name(0) if device=="0" else "No utilizada (CPU)",flush=True)
    print("Pesos iniciales:",weights,"| lote:",batch,"| caché:",cache,"| workers:",settings["workers"],"| AMP:",amp,flush=True)
    t=time.monotonic()
    train_kwargs=dict(data=str(Path(dataset_yaml).resolve()),epochs=settings["epochs"],imgsz=settings["imgsz"],
        batch=batch,device=device,workers=settings["workers"],cache=cache,amp=amp,patience=settings["patience"],
        freeze=settings["freeze"],project=str(Path(run_dir).resolve()),name="training",exist_ok=False,
        fliplr=.5,degrees=8,translate=.12,scale=.35,hsv_h=.01,hsv_s=.25,hsv_v=.25,mosaic=.5,
        close_mosaic=min(10,max(0,settings["epochs"]//5)),resume=False)
    if finetune:
        train_kwargs.update(optimizer="AdamW",lr0=.001)
    model.train(**train_kwargs)
    best=Path(model.trainer.best)
    if not best.is_file(): raise RuntimeError("No se generó best.pt.")
    checked=YOLO(str(best))
    if normalized_names(checked.names)!=expected: raise RuntimeError("Las clases del checkpoint no coinciden con las etiquetas.")
    metrics={}; source="trainer"
    try:
        result=model.trainer.metrics
        if settings["final_val"]:
            result=checked.val(data=str(Path(dataset_yaml).resolve()),imgsz=settings["imgsz"],device=device,plots=False,
                workers=0,project=str(Path(run_dir).resolve()),name="validation",exist_ok=True).results_dict
            source="best_validation"
        for k,v in result.items():
            f=float(v)
            if math.isfinite(f): metrics[k]=f
    except Exception as exc: print("No se pudieron obtener todas las métricas:",exc,flush=True)
    metadata={"labels":labels,"metrics":metrics,"metrics_source":source,"imgsz":settings["imgsz"],
        "architecture":Path(str(weights)).name if not finetune else "checkpoint personalizado",
        "mode":"fine-tuning" if finetune else "transferencia base","settings":settings,"ultralytics_version":ultralytics.__version__,
        "device_actual":device,"cache_actual":cache,"batch_requested":batch,"seconds":round(time.monotonic()-t,1)}
    return best,metadata
