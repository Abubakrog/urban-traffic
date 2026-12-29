"""Named traffic conditions, shared by the live app and the benchmark so both show the same thing."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.sim import *

CAPACITY = .7     # demand scale: the imported network lacks some real turning lanes, so 100% of counted peak flow gridlocks any signal plan
SCEN = {
    "peak": dict(name="Evening peak", hour=17.0, level=CAPACITY, note="Weekday 17:00 demand from DfT counts"),
    "midday": dict(name="Midday", hour=12.0, level=CAPACITY * .8, note="Lighter midday demand"),
    "breakdowns": dict(name="Breakdowns", hour=17.0, level=CAPACITY * .9, note="Three hidden breakdowns block busy roads", incidents=3),
    "event": dict(name="Oval match day", hour=17.0, level=CAPACITY * .85, note="Crowd leaves the Kia Oval: nearby trips tripled", event=(51.4837, -0.1150)),
    "closure": dict(name="Road closed", hour=17.0, level=CAPACITY * .8, note="Brixton Road shut northbound", closure="Brixton Road"),
}
def xy(S, lon, lat):
    import pyproj
    x, y = pyproj.Proj(S["proj"])(lon, lat); return x + S["offset"][0], y + S["offset"][1]
def near(S, lon, lat, ok=lambda e: e["major"] and e["car"], r=400):
    x, y = xy(S, lon, lat); d = {i: min((a - x) ** 2 + (b - y) ** 2 for a, b in e["shape"]) for i, e in S["E"].items() if ok(e) and e["len"] > 25 and e["out"]}
    return min(d, key=d.get)
def flows():
    d = json.load(open(DATA/"net/demand.json")); f = collections.Counter()
    for r in d["routes"]:
        for e in r["edges"]: f[e] += r["daily"]
    return d, f
def factors(key, S, base=None):
    d = json.load(open(DATA/"net/demand.json")); w = np.ones(len(d["routes"])) if base is None else np.array(base, float); ev = SCEN[key].get("event")
    if ev:
        x, y = xy(S, ev[1], ev[0])
        for i, r in enumerate(d["routes"]):
            a = S["E"][r["edges"][0]]["shape"][0]
            if (a[0] - x) ** 2 + (a[1] - y) ** 2 < 550 ** 2: w[i] *= 3
    return w
def incident_edges(S, seed, n):
    _, f = flows(); c = sorted((e for e in S["E"] if S["E"][e]["major"] and S["E"][e]["len"] > 110 and f[e] > 3500), key=lambda e: -f[e])
    return list(np.random.default_rng(seed).choice(c, n, replace=False))
def closure_edge(S, name):
    _, f = flows(); return max((e for e in S["E"] if S["E"][e]["name"] == name and S["E"][e]["len"] > 80), key=lambda e: f[e])
