"""Persistent dataset, event history and line-crossing logic (standard library only)."""
from pathlib import Path
import csv, json, math, random, shutil, sqlite3, uuid
from collections import Counter
from datetime import datetime
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MIN_SAMPLES = 10

def read_json(path, default):
    if not path.exists(): return default
    return json.loads(path.read_text(encoding="utf-8"))

def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)

def labels():
    return read_json(DATA / "labels.json", [])

def add_label(name):
    name = " ".join(name.split())
    if not name: raise ValueError("Escribe una etiqueta.")
    items = labels()
    match = next((x for x in items if x["name"].casefold() == name.casefold()), None)
    if match: return match
    obj = {"id": uuid.uuid4().hex, "name": name}
    items.append(obj)
    write_json(DATA / "labels.json", items)
    return obj

def annotation_rows(path):
    meta=read_json(path.with_suffix(".json"), {})
    if "objects" in meta: return meta["objects"]
    return [{"label_id":path.parent.name,"box":meta["box"]}] if "box" in meta else []

def all_samples():
    return sorted(p for p in (DATA/"samples").glob("*/*.jpg") if p.with_suffix(".json").exists())

def samples(label_id):
    return [p for p in all_samples() if any(a["label_id"]==label_id for a in annotation_rows(p))]

def save_sample(label_id, jpg_bytes, box, pose, group=None, objects=None):
    path = DATA / "samples" / label_id
    path.mkdir(parents=True, exist_ok=True)
    p = path / (uuid.uuid4().hex + ".jpg")
    p.write_bytes(jpg_bytes)
    write_json(p.with_suffix(".json"), {"box": list(box), "pose": pose,
        "group":group or p.stem,"objects":objects or [{"label_id":label_id,"box":list(box)}]})
    return p

def yolo_box(box, width, height):
    x1,y1,x2,y2 = box
    x1,x2 = sorted((max(0,min(width,x1)), max(0,min(width,x2))))
    y1,y2 = sorted((max(0,min(height,y1)), max(0,min(height,y2))))
    if x2-x1 < 5 or y2-y1 < 5: raise ValueError("Recuadro demasiado pequeño.")
    return ((x1+x2)/2/width, (y1+y2)/2/height, (x2-x1)/width, (y2-y1)/height)

def build_dataset(run_dir, preferred_ids=None):
    """Group burst frames to avoid leakage between training and validation."""
    files=all_samples()
    ann={p:annotation_rows(p) for p in files}
    counts=Counter(k for rows in ann.values() for k in {x["label_id"] for x in rows})
    eligible=[x for x in labels() if counts[x["id"]]>=MIN_SAMPLES]
    if not eligible: raise ValueError(f"Necesitas al menos {MIN_SAMPLES} imágenes por clase.")
    if preferred_ids:
        by_id={x["id"]:x for x in eligible}
        missing=[k for k in preferred_ids if k not in by_id]
        if missing: raise ValueError("Faltan muestras de clases ya entrenadas. Restaura el dataset anterior antes de continuar.")
        eligible=[by_id[k] for k in preferred_ids]+[x for x in eligible if x["id"] not in preferred_ids]
    index={x["id"]:i for i,x in enumerate(eligible)}
    # Reject images containing untrained labels rather than silently treating objects as background.
    files=[p for p in files if ann[p] and all(x["label_id"] in index for x in ann[p])]
    groups={}
    for p in files:
        key=read_json(p.with_suffix(".json"),{}).get("group",p.stem)
        groups.setdefault(key,[]).append(p)
    group_counts={k:Counter(c for p in paths for c in {x["label_id"] for x in ann[p]}) for k,paths in groups.items()}
    total=Counter()
    for c in group_counts.values(): total.update(c)
    for obj in eligible:
        k=obj["id"]
        if total[k]<MIN_SAMPLES or sum(k in c for c in group_counts.values())<2:
            raise ValueError(f"{obj['name']}: reúne al menos {MIN_SAMPLES} imágenes útiles en dos tomas independientes (en ráfagas distintas).")
    rng=random.Random(42); keys=list(groups); rng.shuffle(keys)
    goal={k:max(2,round(total[k]*.2)) for k in index}
    val=Counter(); chosen=set()
    while True:
        available=[k for k in keys if k not in chosen and all(total[c]-val[c]-n>=1 for c,n in group_counts[k].items())]
        if not available: break
        def gain(k):
            return sum(min(n,max(0,goal[c]-val[c]))/goal[c] for c,n in group_counts[k].items())
        key=max(available,key=gain)
        if gain(key)<=0: break
        chosen.add(key); val.update(group_counts[key])
    if any(val[k]==0 for k in index):
        raise ValueError("No se pudo separar validación sin mezclar ráfagas. Captura más tomas independientes.")
    target=run_dir/"dataset"
    for key,paths in groups.items():
        split="val" if key in chosen else "train"
        images=target/"images"/split; annotations=target/"labels"/split
        images.mkdir(parents=True,exist_ok=True); annotations.mkdir(parents=True,exist_ok=True)
        for p in paths:
            filename=p.parent.name+"_"+p.stem
            shutil.copy2(p,images/(filename+".jpg"))
            lines=[str(index[x["label_id"]])+" "+" ".join(f"{v:.8f}" for v in x["box"]) for x in ann[p]]
            (annotations/(filename+".txt")).write_text("\n".join(lines)+"\n",encoding="utf-8")
    config=target/"data.yaml"
    config.write_text(json.dumps({"path":target.resolve().as_posix(),"train":"images/train","val":"images/val",
        "names":[x["name"] for x in eligible]},ensure_ascii=False,indent=2),encoding="utf-8")
    return config, eligible

def current_model():
    metadata = read_json(DATA / "models" / "active.json", None)
    if metadata and (DATA / metadata["weights"]).is_file(): return metadata
    return None

def connect_db():
    DATA.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(DATA/"counts.sqlite3")
    db.execute("""CREATE TABLE IF NOT EXISTS counts (
        id INTEGER PRIMARY KEY, recorded_at TEXT NOT NULL, session_id TEXT NOT NULL,
        mode TEXT NOT NULL, label TEXT NOT NULL, quantity INTEGER NOT NULL,
        track_id INTEGER, direction TEXT)""")
    return db

def log_counts(session, mode, rows):
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    with connect_db() as db:
        db.executemany("INSERT INTO counts(recorded_at,session_id,mode,label,quantity,track_id,direction) VALUES(?,?,?,?,?,?,?)",
                       [(now,session,mode,*row) for row in rows])

def history(limit=500):
    with connect_db() as db:
        return db.execute("SELECT recorded_at,mode,label,quantity,session_id,track_id,direction FROM counts ORDER BY id DESC LIMIT ?", (limit,)).fetchall()

def export_history(filename):
    with connect_db() as db, open(filename,"w",newline="",encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["Fecha y hora","Modalidad","Etiqueta","Cantidad","Sesión","ID seguimiento","Dirección"])
        writer.writerows(db.execute("SELECT recorded_at,mode,label,quantity,session_id,track_id,direction FROM counts ORDER BY id"))

class LineCounter:
    """Count stable side changes intersecting a finite line segment, once per track ID."""
    def __init__(self, a, b, direction="ambas", deadband=8, confirm=1, max_gap=1.5):
        self.a, self.b = a,b
        self.direction = direction
        self.length = math.dist(a,b)
        if self.length < 10: raise ValueError("Línea demasiado corta.")
        self.deadband = deadband
        self.states = {}
        self.counted = set()
        self.votes = {}
        self.totals = Counter()
        self.confirm=max(1,int(confirm)); self.max_gap=max_gap
        self.pending={}; self.last_seen={}

    def distance(self, p):
        ax,ay=self.a; bx,by=self.b
        return ((bx-ax)*(p[1]-ay)-(by-ay)*(p[0]-ax))/self.length

    def update(self, track_id, p, label, timestamp=None, confidence=1.0):
        if track_id in self.counted: return None
        if timestamp is not None:
            previous_time=self.last_seen.get(track_id)
            if previous_time is not None and timestamp-previous_time>self.max_gap:
                self.states.pop(track_id,None); self.pending.pop(track_id,None); self.votes.pop(track_id,None)
            self.last_seen[track_id]=timestamp
        self.votes.setdefault(track_id, Counter())[label] += max(.01,float(confidence))
        d = self.distance(p)
        if abs(d) <= self.deadband:
            self.pending.pop(track_id,None)
            return None
        side = 1 if d>0 else -1
        previous = self.states.get(track_id)
        if previous and previous[0]==side:
            self.pending.pop(track_id,None)
            self.states[track_id]=(side,p,d)
            return None
        candidate=self.pending.get(track_id)
        n=candidate[1]+1 if candidate and candidate[0]==side else 1
        first=candidate[2] if candidate and candidate[0]==side else (p,d)
        self.pending[track_id]=(side,n,first)
        if n<self.confirm: return None
        self.pending.pop(track_id,None)
        self.states[track_id]=(side,p,d)
        p,d=first
        if not previous or previous[0]==side: return None
        old_side, old_p, old_d = previous
        t = old_d/(old_d-d)
        x = old_p[0]+t*(p[0]-old_p[0]); y = old_p[1]+t*(p[1]-old_p[1])
        ax,ay=self.a; bx,by=self.b
        u = ((x-ax)*(bx-ax)+(y-ay)*(by-ay))/(self.length**2)
        direction = "- a +" if side>0 else "+ a -"
        if not 0 <= u <= 1 or (self.direction!="ambas" and direction!=self.direction): return None
        winner = self.votes[track_id].most_common(1)[0][0]
        self.counted.add(track_id)
        self.totals[winner] += 1
        return winner, direction
