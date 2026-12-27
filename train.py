"""Entrenamiento local; los pesos activos solo cambian tras finalizar correctamente."""
import argparse,multiprocessing,uuid,json
from pathlib import Path
from core import DATA,build_dataset,write_json,current_model
from training_engine import fit_model,validate_options,PROFILES

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--config",required=True,help="Configuración JSON")
    args=parser.parse_args()
    settings=validate_options(json.loads(args.config))
    previous=current_model()
    if settings["use_active"] and not previous: raise RuntimeError("No hay pesos activos. Selecciona modelo base.")
    preferred=[x["id"] for x in previous["labels"]] if previous else []
    run=DATA/"models"/uuid.uuid4().hex
    run.mkdir(parents=True,exist_ok=True)
    config,items=build_dataset(run,preferred)
    if previous:
        # Protect the previous label contract even when explicitly training from the base.
        current={x["id"]:x["name"] for x in items}
        if any(current.get(x["id"])!=x["name"] for x in previous["labels"]):
            raise RuntimeError("Las etiquetas anteriores ya no coinciden.")
    weights=DATA/previous["weights"] if settings["use_active"] else settings["base_model"]
    print("Clases: "+", ".join(x["name"] for x in items),flush=True)
    best,meta=fit_model(weights,config,run,settings,items)
    if previous and settings["use_active"]: meta["architecture"]=previous.get("architecture","checkpoint personalizado")
    meta["weights"]=best.resolve().relative_to(DATA.resolve()).as_posix()
    write_json(DATA/"models"/"active.json",meta)
    print("Modelo activado correctamente.",flush=True)

if __name__=="__main__":
    multiprocessing.freeze_support()
    main()
