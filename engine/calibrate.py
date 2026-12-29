"""Turns live camera readings into demand: each camera is compared with its own usual level, so blind spots and night-time misses cancel out."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.scenarios import *
import sqlite3, time, datetime as dt
from zoneinfo import ZoneInfo
LON = ZoneInfo("Europe/London"); K = 250.0        # veh/h pseudo-count: damps ratios from quiet 10-second clips

class Calibrator:
    def __init__(self, S, cams):
        self.S, self.cams = S, cams; self.d, self.f = flows(); self.edges = {}
        for c in cams:
            e = near(S, c["lon"], c["lat"], lambda e: e["major"] and e["car"]); x, y = xy(S, c["lon"], c["lat"]); a = S["E"][e]["shape"]; v = np.subtract(a[-1], a[0]); es = [e]
            opp = [i for i, q in S["E"].items() if q["major"] and q["len"] > 15 and i != e and np.dot(v, np.subtract(q["shape"][-1], q["shape"][0])) < 0 and min((p[0]-x)**2 + (p[1]-y)**2 for p in q["shape"]) < 55 ** 2]
            if opp: es.append(max(opp, key=lambda i: self.f[i]))
            self.edges[c["id"]] = es; c["edges"] = es; c["x"], c["y"] = round(x, 1), round(y, 1); c["daily"] = round(sum(self.f[i] for i in es))
        eid = collections.defaultdict(list)
        for i, r in enumerate(self.d["routes"]):
            for e in set(r["edges"]): eid[e].append(i)
        self.cr = {c: sorted({i for e in es for i in eid[e]}) for c, es in self.edges.items()}
    def expected(self, cam, ts):
        h = dt.datetime.fromtimestamp(ts, LON); a = h.hour; f = h.minute / 60; H = self.d["hourly"]
        return sum(self.f[e] for e in self.edges[cam]) * (H[a] * (1 - f) + H[(a + 1) % 24] * f)
    def update(self):
        """-> per-camera live index (1 = usual for this camera and hour), route multipliers, summary."""
        db = DATA/"vision/history.sqlite"
        if not db.exists(): return {}, np.ones(len(self.d["routes"])), dict(n=0, index=1, obs=0)
        con = sqlite3.connect(db, timeout=30); rows = con.execute("select cam, ts, flow, density, stopped, n from obs order by ts").fetchall(); con.close(); by = collections.defaultdict(list)
        for c, ts, fl, de, st, n in rows:
            if c in self.edges: by[c].append((ts, np.log((fl + K) / (self.expected(c, ts) + K)), fl, de, st, n))
        now = time.time(); idx = {}; F = np.zeros(len(self.d["routes"])); Wt = np.full(len(F), 1.5); recent = []
        for c, o in by.items():
            base = float(np.median([q[1] for q in o])); r = [q for q in o if now - q[0] < 2400]; last = o[-1]; h = len(o)
            w = np.array([.5 ** ((r[-1][0] - q[0]) / 900) for q in r]) if r else None
            dev = float(np.dot(w, [q[1] - base for q in r]) / w.sum()) if r else 0.0; dev *= h / (h + 4)      # little history -> stay near 1
            idx[c] = dict(index=round(float(np.exp(dev)), 2), flow=round(last[2]), density=round(last[3], 1), stopped=round(last[4], 2), n=last[5], ts=last[0], obs=h, live=bool(r), expected=round(self.expected(c, last[0])), hist=[[int(q[0]), round(q[2])] for q in o[-60:]])
            if r: recent.append(dev); F[self.cr[c]] += dev; Wt[self.cr[c]] += 1
        g = float(np.mean(recent)) if recent else 0.0
        fac = np.clip(np.exp((F + 1.5 * g) / Wt), .5, 1.6)
        return idx, fac, dict(n=len(recent), index=round(float(np.exp(g)), 2), obs=len(rows))
