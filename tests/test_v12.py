import sys,tempfile,unittest,json,zipfile
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import core,cloud_jobs,cloud_format
from training_engine import PROFILES,choose_cache,validate_options

def settings(active=True):
    return {**PROFILES["Rápido"],"device":"auto","base_model":"yolo11n.pt","use_active":active}

def sample_objects(label):
    for i in range(12):
        core.save_sample(label["id"],b"jpeg",(.5,.5,.3,.3),"frente",group=f"g{i//4}")

class TrainingTests(unittest.TestCase):
    def test_cache_auto(self):
        self.assertEqual(choose_cache("auto",416,100,4*1024**3),"ram")
        self.assertEqual(choose_cache("auto",960,1000,1024**3),False)
        self.assertEqual(choose_cache("off",640,1,1024**3),False)
        self.assertEqual(choose_cache("disk",640,1,1024**3),"disk")
    def test_option_validation(self):
        self.assertEqual(validate_options(settings())["batch"],-1)
        with self.assertRaises(ValueError): validate_options({**settings(),"workers":-2})
    def test_preferred_class_order(self):
        with tempfile.TemporaryDirectory() as d,patch.object(core,"DATA",Path(d)/"data"):
            a,b=core.add_label("A"),core.add_label("B")
            sample_objects(a);sample_objects(b)
            cfg,items=core.build_dataset(Path(d)/"run",[b["id"]])
            self.assertEqual(items,[b,a])
            self.assertEqual(json.loads(cfg.read_text())["names"],["B","A"])
            with self.assertRaises(ValueError): core.build_dataset(Path(d)/"run2",["missing"])

class CloudTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name); self.data=self.root/"data"
        patcher=patch.object(core,"DATA",self.data);patcher.start();self.addCleanup(patcher.stop)
        self.a=core.add_label("pieza A");self.b=core.add_label("pieza B")
        sample_objects(self.a);sample_objects(self.b)
        self.old=self.data/"models"/("a"*32)/"best.pt"
        self.old.parent.mkdir(parents=True);self.old.write_bytes(b"weights-prev")
        core.write_json(self.data/"models/active.json",{"weights":self.old.relative_to(self.data).as_posix(),"labels":[self.b],"architecture":"yolo11n.pt"})
    def prepare(self):
        job_path=self.root/"job.zip"
        job=cloud_jobs.export_job(job_path,settings())
        self.assertEqual(job["labels"],[self.b,self.a])
        newjob,cfg=cloud_format.unpack_job(job_path,self.root/"vm")
        self.assertEqual(job,newjob)
        self.assertEqual(json.loads(cfg.read_text())["path"],cfg.parent.as_posix())
        self.assertEqual((self.root/"vm/initial.pt").read_bytes(),b"weights-prev")
        best=self.root/"trained"/"best.pt";best.parent.mkdir(exist_ok=True);best.write_bytes(b"trained")
        out=self.root/"result.zip"
        cloud_format.pack_result(out,job,best,{"labels":job["labels"],"settings":job["settings"],"metrics":{}})
        return job,out
    def test_roundtrip_and_preserve_old(self):
        job,out=self.prepare()
        meta=cloud_jobs.import_result(out,validator=lambda p:{0:"pieza B",1:"pieza A"})
        self.assertEqual(meta["labels"],job["labels"])
        self.assertEqual((self.data/meta["weights"]).read_bytes(),b"trained")
        self.assertTrue(self.old.exists())
    def test_wrong_names_rejected_without_replacing(self):
        _,out=self.prepare()
        with self.assertRaises(ValueError):cloud_jobs.import_result(out,validator=lambda p:["wrong"])
        self.assertEqual(self.data/core.current_model()["weights"],self.old)
    def test_stale_model_requires_confirmation(self):
        _,out=self.prepare()
        self.old.write_bytes(b"newer weights")
        with self.assertRaises(ValueError):cloud_jobs.import_result(out,validator=lambda p:["pieza B","pieza A"])
        self.assertTrue(cloud_jobs.inspect_result(out)[2])
    def test_tampered_result_weights_rejected(self):
        _,out=self.prepare()
        with zipfile.ZipFile(out) as z: metadata=z.read("result.json")
        with zipfile.ZipFile(out,"w") as z:
            z.writestr("result.json",metadata);z.writestr("best.pt",b"bad")
        with self.assertRaises(ValueError):cloud_jobs.import_result(out,validator=lambda p:["pieza B","pieza A"])
        self.assertEqual(self.data/core.current_model()["weights"],self.old)
    def test_zip_traversal_rejected(self):
        p=self.root/"bad.zip"
        with zipfile.ZipFile(p,"w") as z:z.writestr("../evil","bad")
        with self.assertRaises(ValueError):cloud_format.unpack_job(p,self.root/"unpack")


class FitMockTests(unittest.TestCase):
    def test_fit_uses_active_checkpoint_and_cpu_fallback(self):
        from types import SimpleNamespace, ModuleType
        from training_engine import fit_model
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            old=root/"old.pt"; old.write_bytes(b"old")
            best=root/"training/weights/best.pt"; best.parent.mkdir(parents=True);best.write_bytes(b"best")
            config=root/"data.yaml";config.write_text("{}")
            options=settings(); calls=[]
            class FakeModel:
                def __init__(self,weights):
                    self.names={0:"A"}
                    calls.append(("weights",str(weights)))
                    self.trainer=SimpleNamespace(best=best,metrics={"metrics/mAP50(B)":.7})
                def train(self,**kw): calls.append(("train",kw))
            torch=ModuleType("torch");torch.cuda=SimpleNamespace(is_available=lambda:False)
            ultralytics=ModuleType("ultralytics");ultralytics.YOLO=FakeModel;ultralytics.__version__="8.3.0"
            with patch.dict(sys.modules,{"torch":torch,"ultralytics":ultralytics}):
                found,meta=fit_model(old,config,root,options,[{"id":"id","name":"A"}])
            self.assertEqual(found,best)
            self.assertEqual(calls[0],("weights",str(old)))
            args=calls[1][1]
            self.assertEqual(args["batch"],8)
            self.assertEqual(args["device"],"cpu")
            self.assertFalse(args["amp"]);self.assertFalse(args["resume"])
            self.assertEqual(args["lr0"],.001)
            self.assertEqual(meta["mode"],"fine-tuning")
    def test_cloud_requires_cuda(self):
        from types import SimpleNamespace, ModuleType
        from training_engine import fit_model
        torch=ModuleType("torch");torch.cuda=SimpleNamespace(is_available=lambda:False)
        ultralytics=ModuleType("ultralytics");ultralytics.YOLO=lambda _:None
        with patch.dict(sys.modules,{"torch":torch,"ultralytics":ultralytics}):
            with self.assertRaises(RuntimeError):fit_model("initial.pt","data.yaml","run",settings(),[],cloud=True)

if __name__=="__main__": unittest.main()
