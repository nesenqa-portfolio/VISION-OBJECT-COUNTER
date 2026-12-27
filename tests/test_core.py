import sys, unittest, tempfile, json
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import core

class CountingTests(unittest.TestCase):
    def test_single_crossing_and_no_duplicates(self):
        c=core.LineCounter((50,0),(50,100),deadband=3)
        self.assertIsNone(c.update(1,(20,40),"pieza"))
        self.assertIsNone(c.update(1,(49,40),"pieza"))
        self.assertEqual(c.update(1,(80,40),"pieza"),("pieza","+ a -"))
        self.assertIsNone(c.update(1,(20,40),"pieza"))
        self.assertEqual(c.totals["pieza"],1)
    def test_direction_and_segment(self):
        c=core.LineCounter((50,10),(50,90),direction="- a +")
        c.update(1,(20,50),"A")
        self.assertIsNone(c.update(1,(80,50),"A"))
        self.assertEqual(c.update(1,(20,50),"A"),("A","- a +"))
        c.update(2,(80,5),"A")
        self.assertIsNone(c.update(2,(20,5),"A"))
        self.assertEqual(c.totals["A"],1)
    def test_multiple_and_majority_label(self):
        c=core.LineCounter((50,0),(50,100))
        c.update(1,(20,30),"Pieza A")
        c.update(1,(25,30),"Pieza A")
        c.update(2,(20,60),"Pieza C")
        self.assertEqual(c.update(1,(80,30),"Pieza B"),("Pieza A","+ a -"))
        self.assertEqual(c.update(2,(80,60),"Pieza C"),("Pieza C","+ a -"))
        self.assertEqual(sum(c.totals.values()),2)
    def test_bbox(self):
        self.assertEqual(core.yolo_box((80,80,20,20),100,100),(.5,.5,.6,.6))
        with self.assertRaises(ValueError): core.yolo_box((1,1,2,2),100,100)

class StorageTests(unittest.TestCase):
    def test_registry_dataset_and_history(self):
        with tempfile.TemporaryDirectory() as d,patch.object(core,"DATA",Path(d)):
            a=core.add_label("Pieza A"); b=core.add_label("  pieza  a ")
            self.assertEqual(a,b)
            extra=core.add_label("Otro objeto")
            for _ in range(10): core.save_sample(a["id"],b"test",(.5,.5,.5,.5),"frente")
            core.save_sample(extra["id"],b"test",(.5,.5,.5,.5),"frente")
            # Dataset file-copy topology only; placeholder bytes not used in training.
            conf, labels=core.build_dataset(Path(d)/"run")
            self.assertEqual(labels,[a])
            self.assertEqual(json.loads(conf.read_text())["names"],["Pieza A"])
            self.assertEqual(len(list((conf.parent/"images/train").glob("*.jpg"))),8)
            self.assertEqual(len(list((conf.parent/"images/val").glob("*.jpg"))),2)
            core.log_counts("sesion","Muestral",[("Pieza A",3,None,None),("Otro objeto",0,None,None)])
            core.log_counts("linea","Linea",[("Pieza A",1,9,"+ a -")])
            self.assertEqual(len(core.history()),3)
            p=Path(d)/"historial.csv"; core.export_history(p)
            self.assertIn("Pieza A",p.read_text(encoding="utf-8-sig"))
if __name__=="__main__": unittest.main()
