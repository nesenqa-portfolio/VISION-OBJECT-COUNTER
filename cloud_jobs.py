"""Local export/import. Images leave the PC only if the user uploads the exported job."""
from pathlib import Path
from importlib.metadata import version,PackageNotFoundError
import json, tempfile, zipfile, uuid, shutil, re
import core
from cloud_format import SCHEMA,hash_manifest,hash_file,json_bytes
from training_engine import validate_options,normalized_names

def export_job(destination,settings):
    settings=validate_options(dict(settings))
    dest=Path(destination).resolve(); root=core.DATA.resolve()
    if dest.is_relative_to(root): raise ValueError("Exporta el trabajo fuera de data.")
    previous=core.current_model()
    if settings["use_active"] and not previous: raise ValueError("No hay un modelo activo.")
    preferred=[x["id"] for x in previous["labels"]] if previous else []
    try: library_version=version("ultralytics")
    except PackageNotFoundError: library_version=None
    base=core.DATA/previous["weights"] if previous else None
    base_hash=hash_file(base) if base else None
    with tempfile.TemporaryDirectory(prefix="vision_cloud_") as directory:
        run=Path(directory)
        config,items=core.build_dataset(run,preferred)
        if previous and any(x not in items for x in previous["labels"]): raise ValueError("Las etiquetas del modelo anterior no coinciden.")
        job={"schema":SCHEMA,"job_id":uuid.uuid4().hex,"labels":items,"settings":settings,
             "ultralytics_version":library_version,"initial_sha256":base_hash if settings["use_active"] else None,
             "active_sha_at_export":base_hash,"architecture":previous.get("architecture","checkpoint personalizado") if settings["use_active"] else settings["base_model"]}
        # Remove local absolute paths before transferring.
        config.write_text(json.dumps({"train":"images/train","val":"images/val","names":[x["name"] for x in items]},ensure_ascii=False),encoding="utf-8")
        tmp=dest.with_name(dest.name+".tmp")
        try:
            with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as z:
                z.writestr("job.json",json_bytes(job))
                for p in sorted((run/"dataset").rglob("*")):
                    if p.is_file(): z.write(p,p.relative_to(run).as_posix())
                if settings["use_active"]: z.write(base,"initial.pt")
            with zipfile.ZipFile(tmp) as z:
                if z.testzip() is not None: raise IOError("No se verificó el ZIP exportado.")
            tmp.replace(dest)
        finally:
            if tmp.exists(): tmp.unlink()
        core.write_json(core.DATA/"cloud_jobs"/(job["job_id"]+".json"),job)
    return job

def inspect_result(source):
    with zipfile.ZipFile(source) as z:
        names=z.namelist()
        if len(names)!=len(set(names)) or not {"result.json","best.pt"}.issubset(names) or set(names)-{"result.json","best.pt","results.csv"}:
            raise ValueError("ZIP de resultado no reconocido.")
        result=json.loads(z.read("result.json"))
    job_id=result.get("job_id","")
    if result.get("schema")!=SCHEMA or not re.fullmatch(r"[0-9a-f]{32}",job_id): raise ValueError("Resultado incompatible.")
    job=core.read_json(core.DATA/"cloud_jobs"/(job_id+".json"),None)
    if not job: raise ValueError("No se encuentra el registro de exportación. Importa en la misma instalación que exportó el trabajo (o copia data/cloud_jobs).")
    if hash_manifest(job)!=result.get("job_hash"): raise ValueError("El trabajo no coincide con el resultado.")
    meta=result.get("metadata",{})
    if meta.get("labels")!=job["labels"] or meta.get("settings")!=job["settings"]:
        raise ValueError("Las clases o parámetros no corresponden al trabajo exportado.")
    local={x["id"]:x["name"] for x in core.labels()}
    if any(local.get(x["id"])!=x["name"] for x in job["labels"]): raise ValueError("Las etiquetas locales han cambiado.")
    previous=core.current_model()
    current_hash=hash_file(core.DATA/previous["weights"]) if previous else None
    if previous and any(x not in job["labels"] for x in previous["labels"]):
        raise ValueError("El resultado eliminaría clases del modelo activo. Exporta un nuevo trabajo.")
    stale=current_hash!=job.get("active_sha_at_export")
    return result,job,stale

def import_result(source,allow_stale=False,validator=None):
    result,job,stale=inspect_result(source)
    if stale and not allow_stale: raise ValueError("El modelo activo cambió desde la exportación.")
    run=core.DATA/"models"/uuid.uuid4().hex
    run.mkdir(parents=True)
    best=run/"training/weights/best.pt"; best.parent.mkdir(parents=True)
    try:
        with zipfile.ZipFile(source) as z:
            with z.open("best.pt") as src,best.open("wb") as out: shutil.copyfileobj(src,out)
            if "results.csv" in z.namelist(): (run/"training/results.csv").write_bytes(z.read("results.csv"))
        if hash_file(best)!=result.get("weights_sha256"): raise ValueError("El peso del resultado no supera la verificación SHA-256.")
        if validator is None:
            from ultralytics import YOLO
            validator=lambda p: YOLO(str(p)).names
        if normalized_names(validator(best))!=[x["name"] for x in job["labels"]]:
            raise ValueError("Las clases reales de best.pt no coinciden. El modelo activo no cambió.")
        meta={**result["metadata"],"weights":best.resolve().relative_to(core.DATA.resolve()).as_posix(),
              "cloud_job_id":job["job_id"],"architecture":job["architecture"]}
        core.write_json(core.DATA/"models/active.json",meta)
    except Exception:
        shutil.rmtree(run,ignore_errors=True)
        raise
    return meta
