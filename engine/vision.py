"""Live CCTV ingestion: TfL JamCam clips -> YOLO vehicle detection -> tracks -> flow / density / stopped share.

Run standalone to keep collecting history:  python -m engine.vision --loop
"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from env import *
import json, time, sqlite3, argparse, urllib.request, email.utils, datetime as dt
from concurrent.futures import ThreadPoolExecutor
import numpy as np

W, S, E, N = BBOX
API = "https://api.tfl.gov.uk"
OUT = DATA/"vision"; OUT.mkdir(parents=True, exist_ok=True)
DB = DATA/"vision/history.sqlite"
CLASSES = {1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
STRIDE = 3          # analyse every 3rd frame (about 8 fps)

def get(url, timeout=20, headers=None):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "traffic-prototype/1.0", **(headers or {})}), timeout=timeout)

def cameras():
    """Camera list for the district (cached so the app still starts offline)."""
    f = DATA/"net/cameras.json"
    try:
        cams = []
        for c in json.load(get(f"{API}/Place/Type/JamCam", 30)):
            if W < c["lon"] < E and S < c["lat"] < N:
                p = {q["key"]: q["value"] for q in c["additionalProperties"]}
                cams.append(dict(id=c["id"].replace("JamCams_", ""), name=c["commonName"], lat=c["lat"], lon=c["lon"], view=p.get("view", "").replace("\\/", "/"),
                                 available=p.get("available") == "true", video=p.get("videoUrl"), image=p.get("imageUrl")))
        if cams: json.dump(cams, open(f, "w"), indent=1)
    except Exception as ex: print("camera list: using cache,", ex)
    return json.load(open(f))

def db():
    c = sqlite3.connect(DB, timeout=30)
    c.execute("create table if not exists obs(cam text, ts real, flow real, density real, stopped real, n int, bright real, primary key(cam, ts))")
    return c

def iou(a, b):
    x0, y0 = np.maximum(a[:, None, :2], b[None, :, :2]).transpose(2, 0, 1); x1, y1 = np.minimum(a[:, None, 2:], b[None, :, 2:]).transpose(2, 0, 1)
    i = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None); ar = lambda q: (q[:, 2] - q[:, 0]) * (q[:, 3] - q[:, 1])
    return i / (ar(a)[:, None] + ar(b)[None] - i + 1e-6)

def track(dets, w, h):
    """Greedy IoU + centre-distance tracker with constant-velocity prediction. dets: per frame array [x0,y0,x1,y1,conf,cls]."""
    live, done, nid = [], [], 0
    for f, D in enumerate(dets):
        used = set()
        if live and len(D):
            P = np.array([t["box"] + np.tile(t["v"], 2) * (f - t["f"]) for t in live])
            c = lambda q: (q[:, :2] + q[:, 2:4]) / 2
            dist = np.linalg.norm(c(P)[:, None] - c(D)[None], axis=2); size = np.sqrt((D[:, 2]-D[:, 0]) * (D[:, 3]-D[:, 1]))
            score = iou(P, D[:, :4]) + np.clip(1 - dist / (size[None] * 1.1 + 6), 0, 1) * .6
            for i, j in sorted(np.argwhere(score > .28), key=lambda ij: -score[ij[0], ij[1]]):
                t = live[i]
                if j in used or t["f"] == f: continue
                v = ((D[j, :2] + D[j, 2:4]) - (t["box"][:2] + t["box"][2:])) / 2 / (f - t["f"])
                t["v"] = .6 * t["v"] + .4 * v if len(t["pts"]) > 1 else v
                t.update(box=D[j, :4], f=f); t["pts"].append((f, *D[j, :4])); t["cls"].append(int(D[j, 5])); used.add(j)
        for j in range(len(D)):
            if j not in used: live.append(dict(id=nid, box=D[j, :4], v=np.zeros(2), f=f, pts=[(f, *D[j, :4])], cls=[int(D[j, 5])])); nid += 1
        done += [t for t in live if f - t["f"] > 6]; live = [t for t in live if f - t["f"] <= 6]
    return [t for t in done + live if len(t["pts"]) >= 4]

class Vision:
    def __init__(self):
        self.model, self.seen = None, {}
    def load(self):
        if self.model: return
        import torch
        from ultralytics import YOLO
        self.dev = 0 if torch.cuda.is_available() else "cpu"
        self.model = YOLO(str(ROOT/"models/yolo11s.pt"))
    def fetch(self, cam):
        try:
            r = get(cam["video"], 15, {"If-Modified-Since": self.seen[cam["id"]]} if cam["id"] in self.seen else None)
            lm = r.headers["Last-Modified"]; (OUT/f"{cam['id']}.new").write_bytes(r.read()); self.seen[cam["id"]] = lm
            return cam, email.utils.parsedate_to_datetime(lm).timestamp()
        except Exception: return cam, None        # 304 not modified, or camera offline
    def analyse(self, cam, ts):
        import cv2
        new = OUT/f"{cam['id']}.new"; v = cv2.VideoCapture(str(new)); fps = v.get(5) or 25; frames, k = [], 0
        while True:
            ok, fr = v.read()
            if not ok: break
            if k % STRIDE == 0: frames.append(fr)
            k += 1
        v.release()
        if len(frames) < 10: return None
        h, w = frames[0].shape[:2]; dets = []
        for i in range(0, len(frames), 24):
            for r in self.model.predict(frames[i:i+24], imgsz=640, conf=.22, classes=list(CLASSES), device=self.dev, verbose=False, agnostic_nms=True):
                d = r.boxes.data.cpu().numpy().astype(float); dets.append(d[(d[:, 1] > 12)] if len(d) else d.reshape(0, 6))
        dur = k / fps; tr = track(dets, w, h); moving = 0; stopped = 0; out = []
        for t in tr:
            p = np.array(t["pts"]); c = (p[:, 1:3] + p[:, 3:5]) / 2; size = np.sqrt(((p[:, 3]-p[:, 1]) * (p[:, 4]-p[:, 2])).mean())
            mv = np.linalg.norm(c[-1] - c[0]) > max(12, .5 * size); moving += mv; stopped += not mv
            out.append(dict(id=t["id"], cls=CLASSES[max(set(t["cls"]), key=t["cls"].count)], moving=bool(mv), pts=[[int(q[0])] + [round(float(a), 1) for a in q[1:]] for q in t["pts"]]))
        res = dict(cam=cam["id"], ts=ts, flow=moving * 3600 / dur, density=float(np.mean([len(d) for d in dets])), stopped=stopped / max(1, len(tr)),
                   n=len(tr), bright=float(np.mean(frames[len(frames)//2])), moving=int(moving), dur=round(dur, 2))
        for _ in range(20):                       # swap clip and tracks together so the boxes always match the video
            try: os.replace(new, OUT/f"{cam['id']}.mp4"); break
            except PermissionError: time.sleep(.1)  # clip is being streamed to a browser (Windows lock)
        else: return None
        json.dump({**res, "w": w, "h": h, "fps": fps / STRIDE, "tracks": out}, open(OUT/f"{cam['id']}.json", "w"))
        return res
    def cycle(self, cams):
        self.load(); con = db(); out = []
        with ThreadPoolExecutor(8) as ex:
            for cam, ts in ex.map(self.fetch, [c for c in cams if c["available"]]):
                if ts is None: continue
                if con.execute("select 1 from obs where cam=? and ts=?", (cam["id"], ts)).fetchone() and (OUT/f"{cam['id']}.json").exists(): continue
                if (r := self.analyse(cam, ts)):
                    con.execute("insert or replace into obs values(?,?,?,?,?,?,?)", (r["cam"], ts, r["flow"], r["density"], r["stopped"], r["n"], r["bright"])); con.commit(); out.append(r)
        con.close(); return out

def disruptions():
    """Live TfL road disruptions inside the district."""
    try:
        out = []
        for d in json.load(get(f"{API}/Road/all/Disruption", 20)):
            lon, lat = json.loads(d["point"])
            if W < lon < E and S < lat < N:
                out.append(dict(id=d["id"], lon=lon, lat=lat, severity=d["severity"], category=d["category"], text=d.get("comments", ""), update=d.get("currentUpdate", ""), closed=any(s.get("closure") in ("Closed", "Partial Closed") for s in d.get("streets", []))))
        json.dump(out, open(DATA/"net/disruptions.json", "w")); return out
    except Exception as ex:
        print("disruptions: using cache,", ex); f = DATA/"net/disruptions.json"; return json.load(open(f)) if f.exists() else []

if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--loop", action="store_true"); a = a.parse_args(); cams, V = cameras(), Vision()
    while True:
        t = time.time(); r = V.cycle(cams)
        print(dt.datetime.now().strftime("%H:%M:%S"), len(r), "clips in", round(time.time() - t, 1), "s | moving", sum(x["moving"] for x in r), "tracks", sum(x["n"] for x in r), flush=True)
        if not a.loop: break
        time.sleep(max(5, 120 - (time.time() - t)))
