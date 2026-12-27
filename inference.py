"""Latest-frame asynchronous inference with ordered, non-dropped processed results."""
from threading import Thread, Event
from queue import Queue, Empty, Full
from time import monotonic

class Inference:
    def __init__(self,weights,mode,args,tracker):
        self.stop_event=Event()
        self.input=Queue(maxsize=1); self.output=Queue(maxsize=1)
        self.thread=Thread(target=self.run,args=(weights,mode,args,tracker),daemon=True)
        self.thread.start()
    def offer(self,frame,stamp):
        if self.stop_event.is_set(): return
        try: self.input.put_nowait((frame,stamp))
        except Full:
            try: self.input.get_nowait()
            except Empty: pass
            try: self.input.put_nowait((frame,stamp))
            except Full: pass
    def send(self,item):
        while not self.stop_event.is_set():
            try: self.output.put(item,timeout=.1); return
            except Full: pass
    def run(self,weights,mode,args,tracker):
        try:
            import torch
            from ultralytics import YOLO
            model=YOLO(weights)
            if args.get("device")=="auto": args["device"]="0" if torch.cuda.is_available() else "cpu"
            if args.get("device")=="0" and torch.cuda.is_available(): args["half"]=True
            while not self.stop_event.is_set():
                try: frame,stamp=self.input.get(timeout=.1)
                except Empty: continue
                t=monotonic()
                result=(model.track(frame,persist=True,tracker=tracker,**args) if mode=="linea" else model.predict(frame,**args))[0]
                boxes=result.boxes; rows=[]
                if boxes is not None:
                    coords=boxes.xyxy.cpu().tolist(); classes=boxes.cls.int().cpu().tolist()
                    confs=boxes.conf.cpu().tolist()
                    ids=boxes.id.int().cpu().tolist() if boxes.id is not None else [None]*len(coords)
                    rows=list(zip(coords,classes,confs,ids))
                self.send(("frame",frame,stamp,rows,monotonic()-t))
        except Exception as exc: self.send(("error",str(exc)))
    def stop(self): self.stop_event.set()
