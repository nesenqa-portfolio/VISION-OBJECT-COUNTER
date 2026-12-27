import sys, unittest, tempfile, json, zipfile
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import core,storage

class Stability(unittest.TestCase):
    def test_hysteresis_and_confirmation(self):
        c=core.LineCounter((50,0),(50,100),confirm=2,deadband=5)
        for point in [(20,20),(22,20),(80,20),(49,20),(23,20),(80,20)]:
            self.assertIsNone(c.update(1,point,"A"))
        self.assertEqual(c.update(1,(81,20),"A"),("A","+ a -"))
        self.assertIsNone(c.update(1,(20,20),"A"))
    def test_gap_does_not_create_phantom_cross(self):
        c=core.LineCounter((50,0),(50,100),confirm=2,max_gap=1)
        c.update(1,(20,30),"A",0); c.update(1,(22,30),"A",.1)
        self.assertIsNone(c.update(1,(80,30),"A",2.0))
        self.assertIsNone(c.update(1,(81,30),"A",2.1))
        self.assertEqual(sum(c.totals.values()),0)
    def test_weighted_class(self):
        c=core.LineCounter((50,0),(50,100),confirm=2)
        c.update(1,(20,30),"A",0,.9); c.update(1,(22,30),"A",.1,.9)
        c.update(1,(70,30),"B",.2,.4)
        self.assertEqual(c.update(1,(80,30),"B",.3,.4),("A","+ a -"))

class Dataset(unittest.TestCase):
    def test_bursts_and_multi_labels(self):
        with tempfile.TemporaryDirectory() as d,patch.object(core,"DATA",Path(d)):
            a,b=core.add_label("A"),core.add_label("B")
            ids={}
            for group in ("g1","g2","g3"):
                for _ in range(5):
                    p=core.save_sample(a["id"],b"jpeg",(.3,.3,.2,.2),"pose",group=group,objects=[
                        {"label_id":a["id"],"box":[.3,.3,.2,.2]},{"label_id":b["id"],"box":[.7,.7,.2,.2]}])
                    ids[p.stem]=group
            self.assertEqual(len(core.samples(b["id"])),15)
            cfg,items=core.build_dataset(Path(d)/"run")
            self.assertEqual(items,[a,b])
            train={ids[p.stem.split("_")[-1]] for p in (cfg.parent/"images/train").glob("*.jpg")}
            val={ids[p.stem.split("_")[-1]] for p in (cfg.parent/"images/val").glob("*.jpg")}
            self.assertFalse(train&val)
            label=next((cfg.parent/"labels/train").glob("*.txt")).read_text().splitlines()
            self.assertEqual([x.split()[0] for x in label],["0","1"])
    def test_single_burst_refused(self):
        with tempfile.TemporaryDirectory() as d,patch.object(core,"DATA",Path(d)):
            a=core.add_label("A")
            for _ in range(12): core.save_sample(a["id"],b"x",(.5,.5,.4,.4),"pose",group="one")
            with self.assertRaises(ValueError): core.build_dataset(Path(d)/"run")

class Storage(unittest.TestCase):
    def test_cleanup_preserves_active_sources_and_history(self):
        with tempfile.TemporaryDirectory() as d,patch.object(core,"DATA",Path(d)):
            a=core.add_label("A")
            source=core.save_sample(a["id"],b"source",(.5,.5,.4,.4),"pose")
            core.log_counts("s","Muestral",[("A",1,None,None)])
            new=Path(d)/"models"/("a"*32); old=Path(d)/"models"/("b"*32)
            for p in (new,old):
                (p/"training/weights").mkdir(parents=True)
                (p/"training/weights/best.pt").write_bytes(b"best")
                (p/"training/weights/last.pt").write_bytes(b"last")
                (p/"dataset").mkdir()
                (p/"dataset/image.jpg").write_bytes(b"temp")
            rel=(new/"training/weights/best.pt").relative_to(d).as_posix()
            core.write_json(Path(d)/"models/active.json",{"weights":rel,"labels":[a]})
            storage.cleanup(old=True,checkpoints=True)
            self.assertTrue((Path(d)/rel).exists())
            self.assertFalse(old.exists()); self.assertFalse((new/"dataset").exists())
            self.assertFalse((new/"training/weights/last.pt").exists())
            self.assertTrue(source.exists()); self.assertEqual(len(core.history()),1)
    def test_archive_restore_and_model_export(self):
        with tempfile.TemporaryDirectory() as d,patch.object(core,"DATA",Path(d)/"data"):
            a=core.add_label("A")
            sample=core.save_sample(a["id"],b"original",(.5,.5,.4,.4),"pose")
            model=core.DATA/"models"/("a"*32)/"best.pt"
            model.parent.mkdir(parents=True); model.write_bytes(b"weights")
            core.write_json(core.DATA/"models/active.json",{"weights":model.relative_to(core.DATA).as_posix(),"labels":[a]})
            arc=Path(d)/"archive.zip"
            storage.archive_and_release(arc)
            self.assertFalse(sample.exists()); self.assertTrue(model.exists())
            self.assertEqual(storage.restore_samples(arc),1); self.assertEqual(sample.read_bytes(),b"original")
            sample.write_bytes(b"changed")
            with self.assertRaises(ValueError): storage.restore_samples(arc)
            self.assertEqual(sample.read_bytes(),b"changed")
            out=Path(d)/"model.zip"; storage.export_model(out)
            with zipfile.ZipFile(out) as z:
                self.assertEqual(z.read("models/portable/best.pt"),b"weights")
                self.assertEqual(json.loads(z.read("models/active.json"))["weights"],"models/portable/best.pt")

if __name__=="__main__": unittest.main()
