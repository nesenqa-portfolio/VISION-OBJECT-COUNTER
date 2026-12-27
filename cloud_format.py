"""Portable, versioned job/result ZIP format; no local paths in manifest."""
from pathlib import Path
import hashlib,json,re,zipfile,shutil

SCHEMA="vision-cloud-v1"
def json_bytes(obj):
    return json.dumps(obj,ensure_ascii=False,sort_keys=True,separators=(",",":")).encode("utf-8")
def hash_manifest(obj): return hashlib.sha256(json_bytes(obj)).hexdigest()
def hash_file(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
    return h.hexdigest()
def safe_job_name(name):
    return name in ("job.json","dataset/data.yaml","initial.pt") or bool(re.fullmatch(r"dataset/(images|labels)/(train|val)/[0-9a-f]{32}_[0-9a-f]{32}\.(jpg|txt)",name))
def read_job(archive):
    with zipfile.ZipFile(archive) as z:
        names=z.namelist()
        if len(names)!=len(set(names)) or any(not safe_job_name(n) for n in names):
            raise ValueError("El paquete contiene rutas no admitidas.")
        job=json.loads(z.read("job.json"))
    if job.get("schema")!=SCHEMA or not re.fullmatch(r"[0-9a-f]{32}",job.get("job_id","")):
        raise ValueError("Paquete de entrenamiento incompatible.")
    if not job.get("labels"): raise ValueError("Paquete sin clases.")
    return job

def unpack_job(archive,destination):
    job=read_job(archive)
    dest=Path(destination).resolve()
    dest.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for n in z.namelist():
            p=dest/n
            if not p.resolve().is_relative_to(dest): raise ValueError("Ruta de paquete inválida.")
            p.parent.mkdir(parents=True,exist_ok=True)
            with z.open(n) as src,p.open("wb") as out: shutil.copyfileobj(src,out)
    weights=dest/"initial.pt"
    if job["settings"]["use_active"]:
        if not weights.is_file() or hash_file(weights)!=job["initial_sha256"]:
            raise ValueError("Los pesos iniciales no coinciden con el paquete.")
    elif weights.exists(): raise ValueError("Paquete base contiene pesos inesperados.")
    config=dest/"dataset/data.yaml"
    # Replace any path with the VM's real path.
    cfg=json.loads(config.read_text(encoding="utf-8"))
    expected=[x["name"] for x in job["labels"]]
    if cfg.get("names")!=expected: raise ValueError("Las clases del dataset no coinciden con el manifiesto.")
    config.write_text(json.dumps({"path":config.parent.as_posix(),"train":"images/train","val":"images/val","names":expected},
        ensure_ascii=False,indent=2),encoding="utf-8")
    return job,config

def pack_result(destination,job,best,metadata):
    best=Path(best); dest=Path(destination)
    if not best.is_file(): raise ValueError("No existe best.pt.")
    if metadata["labels"]!=job["labels"]: raise ValueError("Resultado con etiquetas diferentes al trabajo exportado.")
    result={"schema":SCHEMA,"job_id":job["job_id"],"job_hash":hash_manifest(job),
            "weights_sha256":hash_file(best),"metadata":metadata}
    tmp=dest.with_name(dest.name+".tmp")
    try:
        with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as z:
            z.writestr("result.json",json_bytes(result)); z.write(best,"best.pt")
            report=best.parent.parent/"results.csv"
            if report.is_file(): z.write(report,"results.csv")
        with zipfile.ZipFile(tmp) as z:
            if z.testzip() is not None: raise IOError("ZIP de resultado inválido.")
        tmp.replace(dest)
    finally:
        if tmp.exists(): tmp.unlink()
    return dest
