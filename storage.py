"""Conservative cleanup and verified backup helpers. Never removes source samples automatically."""
from pathlib import Path
import re, shutil, zipfile
import core

def size(path):
    if path.is_file(): return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file() and not p.is_symlink()) if path.exists() else 0

def cleanup_candidates(old=False, checkpoints=False):
    root=core.DATA/"models"; meta=core.current_model()
    active=(core.DATA/meta["weights"]).resolve() if meta else None
    # No valid active model: do not assume a failed/incomplete model is disposable.
    if active is None: return []
    paths=[]
    for run in root.iterdir():
        if not run.is_dir() or run.is_symlink() or not re.fullmatch(r"[0-9a-f]{32}",run.name): continue
        is_active=active.is_relative_to(run.resolve())
        if old and not is_active:
            paths.append(run); continue
        dataset=run/"dataset"
        if dataset.is_dir() and not active.is_relative_to(dataset.resolve()) and not dataset.is_symlink():
            paths.append(dataset)
        if checkpoints:
            last=run/"training"/"weights"/"last.pt"
            if last.is_file() and not last.is_symlink() and last.resolve()!=active: paths.append(last)
    return paths

def cleanup(old=False, checkpoints=False):
    paths=cleanup_candidates(old,checkpoints)
    freed=0
    for p in paths:
        n=size(p)
        if p.is_dir(): shutil.rmtree(p)
        else: p.unlink()
        freed+=n
    return freed

def backup_samples(destination):
    dest=Path(destination).resolve()
    root=core.DATA.resolve()
    if dest.is_relative_to(root): raise ValueError("Guarda el respaldo fuera de la carpeta data.")
    files=[p for p in (root/"samples").rglob("*") if p.is_file() and not p.is_symlink()]
    if (root/"labels.json").is_file(): files.append(root/"labels.json")
    if not files: raise ValueError("No hay muestras que respaldar.")
    tmp=dest.with_name(dest.name+".tmp")
    try:
        with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as z:
            for p in files: z.write(p,p.relative_to(root).as_posix())
        with zipfile.ZipFile(tmp) as z:
            if z.testzip() is not None or len(z.infolist())!=len(files): raise IOError("Respaldo inválido.")
        tmp.replace(dest)
    finally:
        if tmp.exists(): tmp.unlink()
    return dest

def export_model(destination):
    meta=core.current_model()
    if not meta: raise ValueError("No existe un modelo activo.")
    dest=Path(destination).resolve()
    root=core.DATA.resolve()
    if dest.is_relative_to(root): raise ValueError("Exporta fuera de la carpeta data.")
    weights=root/meta["weights"]
    import json
    portable={**meta,"weights":"models/portable/best.pt"}
    tmp=dest.with_name(dest.name+".tmp")
    try:
        with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as z:
            z.write(weights,"models/portable/best.pt")
            z.writestr("models/active.json",json.dumps(portable,ensure_ascii=False,indent=2))
            z.writestr("labels.json",json.dumps(meta["labels"],ensure_ascii=False,indent=2))
        with zipfile.ZipFile(tmp) as z:
            if z.testzip() is not None: raise IOError("Modelo exportado inválido.")
        tmp.replace(dest)
    finally:
        if tmp.exists(): tmp.unlink()
    return dest

def archive_and_release(destination):
    """Verify archive contents against originals before unlinking only paired sample files."""
    import hashlib
    root=core.DATA.resolve()
    selected=[q for p in core.all_samples() for q in (p,p.with_suffix(".json"))]
    if not selected: raise ValueError("No hay muestras completas para archivar.")
    dest=backup_samples(destination)
    with zipfile.ZipFile(dest) as z:
        for p in selected:
            if p.is_symlink() or not p.resolve().is_relative_to(root): raise ValueError("Ruta de muestra inválida.")
            key=p.relative_to(root).as_posix()
            if hashlib.sha256(z.read(key)).digest()!=hashlib.sha256(p.read_bytes()).digest():
                raise IOError("El respaldo no coincide con las muestras originales.")
    n=sum(size(p) for p in selected)
    for p in selected: p.unlink()
    return n

def restore_samples(source):
    """Merge verified sample archive without overwriting different content."""
    import json
    root=core.DATA.resolve()
    with zipfile.ZipFile(source) as z:
        if z.testzip() is not None: raise IOError("ZIP dañado.")
        entries=z.namelist()
        wanted=[n for n in entries if re.fullmatch(r"samples/[0-9a-f]{32}/[0-9a-f]{32}\.(jpg|json)",n)]
        if not wanted or "labels.json" not in entries: raise ValueError("No es un respaldo compatible de muestras.")
        if len(wanted)!=len(set(wanted)): raise ValueError("El respaldo contiene archivos duplicados.")
        incoming=json.loads(z.read("labels.json"))
        existing=core.labels()
        by_id={x["id"]:x for x in existing}
        by_name={x["name"].casefold():x for x in existing}
        for obj in incoming:
            if not re.fullmatch(r"[0-9a-f]{32}",obj["id"]): raise ValueError("Etiqueta inválida.")
            if (obj["id"] in by_id and by_id[obj["id"]]!=obj) or (obj["name"].casefold() in by_name and by_name[obj["name"].casefold()]!=obj):
                raise ValueError("Conflicto de etiquetas; restaura en una instalación separada.")
            if obj["id"] not in by_id: existing.append(obj); by_id[obj["id"]]=obj; by_name[obj["name"].casefold()]=obj
        paths=[]
        for name in wanted:
            p=root/name
            if not p.resolve().is_relative_to(root) or p.is_symlink(): raise ValueError("Ruta inválida.")
            if p.exists() and p.read_bytes()!=z.read(name): raise ValueError("Conflicto de imágenes o anotaciones. No se sobrescribió nada.")
            paths.append((name,p))
        for name,p in paths:
            if not p.exists():
                p.parent.mkdir(parents=True,exist_ok=True)
                p.write_bytes(z.read(name))
        core.write_json(root/"labels.json",existing)
    return len(wanted)//2
