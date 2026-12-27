"""Run on a GPU VM. Only reads an explicitly uploaded Vision Object Counter job."""
from pathlib import Path
import uuid
from cloud_format import read_job,unpack_job,pack_result
from training_engine import fit_model

def run_cloud(archive,work_root,output_root):
    job=read_job(archive)
    work=Path(work_root)/job["job_id"]/uuid.uuid4().hex
    job,config=unpack_job(archive,work)
    output=Path(output_root)/job["job_id"]/uuid.uuid4().hex
    output.mkdir(parents=True,exist_ok=False)
    weights=work/"initial.pt" if job["settings"]["use_active"] else job["settings"]["base_model"]
    best,metadata=fit_model(weights,config,output,job["settings"],job["labels"],cloud=True)
    metadata["architecture"]=job["architecture"]
    result=output/("vision_training_result_"+job["job_id"][:8]+".zip")
    pack_result(result,job,best,metadata)
    return result
