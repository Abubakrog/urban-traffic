"""DfT counts -> edge targets -> route library with hourly rates (historical demand model)."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from env import *
import json, glob, subprocess, math, collections, numpy as np, sumolib, xml.etree.ElementTree as ET
from scipy.optimize import lsq_linear
from scipy.sparse import lil_matrix
W, S, E, N = BBOX
net = sumolib.net.readNet(str(NET))
# ---- hourly profile from raw manual counts (07-18h); night hours tapered from the TRL-style urban shape
by = collections.defaultdict(lambda: collections.defaultdict(list))
for f in glob.glob(str(DATA/"raw/raw_*.json")):
    for r in json.load(open(f))["data"]:
        if r["road_type"] == "Major": by[(r["count_point_id"], r["direction_of_travel"], r["count_date"])][r["hour"]].append(r["all_motor_vehicles"])
shape = []
for h in by.values():
    if len(h) == 12: v = np.array([np.mean(h[k]) for k in range(7, 19)]); shape += [v / v.mean()] if v.mean() > 50 else []
day = np.mean(shape, 0)
night = {0: .32, 1: .22, 2: .17, 3: .15, 4: .20, 5: .42, 6: .75, 19: .92, 20: .78, 21: .68, 22: .58, 23: .45}   # assumed, not measured
hourly = np.array([day[h - 7] if 7 <= h <= 18 else night[h] for h in range(24)]); hourly /= hourly.sum()
print("count-days", len(shape), "peak share", hourly.max().round(3))
# ---- match directional count points to edges
comp = {"N": 90, "E": 0, "S": 270, "W": 180}
targets, meta = {}, []
for f in glob.glob(str(DATA/"raw/aadf_*.json")):
    for r in json.load(open(f))["data"]:
        lon, lat = float(r["longitude"]), float(r["latitude"])
        if not (W < lon < E and S < lat < N) or r["direction_of_travel"] not in comp: continue
        x, y = net.convertLonLat2XY(lon, lat); best = None
        for e, d in net.getNeighboringEdges(x, y, 90):
            if not e.allows("passenger"): continue
            major = any(k in e.getType() for k in ("trunk", "primary", "secondary", "tertiary"))
            if r["road_type"] == "Major" and not any(k in e.getType() for k in ("trunk", "primary")): continue
            (x0, y0), (x1, y1) = e.getFromNode().getCoord(), e.getToNode().getCoord()
            a = math.degrees(math.atan2(y1 - y0, x1 - x0)); diff = abs((a - comp[r["direction_of_travel"]] + 180) % 360 - 180)
            if diff > 75: continue
            s = d + diff * .3 + (0 if e.getLength() > 15 else 15)
            if best is None or s < best[0]: best = (s, e)
        if best and best[1].getID() not in targets:
            targets[best[1].getID()] = r["all_motor_vehicles"]
            meta.append(dict(edge=best[1].getID(), road=r["road_name"], dir=r["direction_of_travel"], aadf=r["all_motor_vehicles"], point=r["count_point_id"], method=r["estimation_method"], lon=lon, lat=lat))
print("matched count edges", len(targets), "total AADF", sum(targets.values()))
# ---- candidate routes
raw = DATA/"raw"; tools = SUMO_HOME/"tools"; nul = subprocess.DEVNULL
if not (raw/"cand.rou.xml").exists():
    subprocess.run([sys.executable, str(tools/"randomTrips.py"), "-n", str(NET), "-o", str(raw/"cand.trips.xml"), "-r", str(raw/"cand.rou.xml"),
      "-b", "0", "-e", "14000", "-p", "1", "--fringe-factor", "25", "--min-distance", "900", "--lanes", "--speed-exponent", "2", "--seed", "7", "--validate",
      "--edge-permission", "passenger", "--random-routing-factor", "1.5", "--duarouter-weights.priority-factor", "2"], check=True, stdout=nul, env={**os.environ, "PYTHONPATH": str(PKGS)})
uniq = {}
for v in ET.parse(raw/"cand.rou.xml").getroot().iter("route"): uniq.setdefault(v.get("edges"), None)
routes = [r.split() for r in uniq]; L = {e.getID(): e.getLength() for e in net.getEdges()}
# through traffic belongs on main roads: small streets are only allowed near a trip's start or end
MAJ = {e.getID(): any(k in e.getType() for k in ("trunk", "primary", "secondary", "tertiary")) for e in net.getEdges()}
def ok(r):
    tot = sum(L[e] for e in r); p = 0; mid = 0
    for e in r:
        p += L[e]
        if not MAJ[e] and e not in targets and 350 < p < tot - 350: mid += L[e]
    return mid < 160 and tot > 700
n0 = len(routes); routes = [r for r in routes if ok(r)]; print("dropped rat-runs", n0 - len(routes))
idx = {e: i for i, e in enumerate(targets)}; b = np.array(list(targets.values()), float)
A = lil_matrix((len(idx) + len(routes), len(routes))); lam = 0.05
for j, r in enumerate(routes):
    for e in r:
        if e in idx: A[idx[e], j] = 1
    A[len(idx) + j, j] = lam
prior = 9.0
sol = lsq_linear(A.tocsr(), np.r_[b, np.full(len(routes), lam * prior)], (0, 900), max_iter=120).x
fit = np.asarray(A[:len(idx)] @ sol)
geh = np.sqrt(2 * (fit/16 - b/16) ** 2 / (fit/16 + b/16 + 1e-9))
print("routes", len(routes), "daily veh", sol.sum().round(), "GEH<5:", (geh < 5).mean().round(3), "R2", (1 - ((fit-b)**2).sum()/((b-b.mean())**2).sum()).round(3))
for m, f in zip(meta, fit): m["fitted"] = round(float(f))
lib = [{"edges": r, "daily": round(float(s), 2)} for r, s in zip(routes, sol) if s > .3]
json.dump({"routes": lib, "hourly": hourly.round(5).tolist(), "counts": meta, "measured_hours": [7, 18],
           "geh5": float((geh < 5).mean())}, open(DATA/"net/demand.json", "w"))
print("kept", len(lib), "peak hour veh", round(sum(r["daily"] for r in lib) * hourly.max()))
