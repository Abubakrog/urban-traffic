"""OSM tiles -> merged road file + context layers -> SUMO network."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from env import *
import json, subprocess, glob, xml.etree.ElementTree as ET

ROADS = {"trunk","primary","secondary","tertiary","unclassified","residential","living_street",
         "trunk_link","primary_link","secondary_link","tertiary_link"}
nodes, ways, rels = {}, {}, {}
TILES = sorted(glob.glob(str(DATA/"raw/osm/*.osm")))
if not TILES: sys.exit("No map tiles in data/raw/osm. Export the BBOX area from openstreetmap.org as .osm files there first; the built network is already in data/net.")
for f in TILES:
    for e in ET.parse(f).getroot():
        d = {"node": nodes, "way": ways, "relation": rels}.get(e.tag)
        if d is not None: d.setdefault(e.get("id"), e)
tags = lambda e: {t.get("k"): t.get("v") for t in e.findall("tag")}
ll = lambda n: [round(float(nodes[n].get("lon")), 6), round(float(nodes[n].get("lat")), 6)]
W, S, E, N = BBOX

out, used, keep = ET.Element("osm", version="0.6"), set(), {}
ctx = {"water": [], "park": [], "rail": [], "poi": []}
def rings(rel):
    """Join outer member ways of a multipolygon into rings."""
    segs = [[r.get("ref") for r in ways[m.get("ref")].findall("nd")] for m in rel.findall("member")
            if m.get("type") == "way" and m.get("role") in ("outer", "") and m.get("ref") in ways]
    res = []
    while segs:
        cur = segs.pop(0); hit = True
        while hit and cur[0] != cur[-1]:
            hit = False
            for i, s in enumerate(segs):
                if s[0] == cur[-1]: cur += s[1:]
                elif s[-1] == cur[-1]: cur += s[::-1][1:]
                elif s[-1] == cur[0]: cur = s + cur[1:]
                elif s[0] == cur[0]: cur = s[::-1] + cur[1:]
                else: continue
                segs.pop(i); hit = True; break
        res.append(cur)
    return res
def kind(t):
    if t.get("natural") == "water" or t.get("waterway") == "riverbank": return "water"
    if t.get("leisure") in ("park", "common", "garden") and t.get("access") != "private": return "park"
def poi(t):
    if t.get("amenity") == "hospital": return "hospital"
    if t.get("amenity") == "fire_station": return "fire"
    if t.get("emergency") == "ambulance_station" : return "ambulance"
    if t.get("amenity") == "police": return "police"
for i, w in ways.items():
    t, nd = tags(w), [r.get("ref") for r in w.findall("nd")]
    nd = [n for n in nd if n in nodes]
    if t.get("highway") in ROADS and t.get("access") not in ("private", "no") and any(
            W <= ll(n)[0] <= E and S <= ll(n)[1] <= N for n in nd):
        keep[i] = w; used |= set(nd)
    if (k := kind(t)) and len(nd) > 3: ctx[k].append([ll(n) for n in nd])
    if t.get("railway") == "rail" and t.get("tunnel") != "yes" and t.get("service") is None: ctx["rail"].append([ll(n) for n in nd])
    if (p := poi(t)): 
        c = [ll(n) for n in nd]; ctx["poi"].append({"kind": p, "name": t.get("name", p), "lon": sum(x for x,_ in c)/len(c), "lat": sum(y for _,y in c)/len(c)})
for r in rels.values():
    t = tags(r)
    if (k := kind(t)): ctx[k] += [[ll(n) for n in g if n in nodes] for g in rings(r)]
    if (p := poi(t)):
        c = [ll(n) for g in rings(r) for n in g if n in nodes]
        if c: ctx["poi"].append({"kind": p, "name": t.get("name", p), "lon": sum(x for x,_ in c)/len(c), "lat": sum(y for _,y in c)/len(c)})
for n in nodes.values():
    if (p := poi(tags(n))): ctx["poi"].append({"kind": p, "name": tags(n).get("name", p), "lon": float(n.get("lon")), "lat": float(n.get("lat"))})
for n in used: out.append(nodes[n])
for w in keep.values(): out.append(w)
for r in rels.values():
    if tags(r).get("type") == "restriction" and all(m.get("ref") in (keep if m.get("type") == "way" else used) for m in r.findall("member")): out.append(r)
ET.ElementTree(out).write(DATA/"raw/area.osm", encoding="utf-8", xml_declaration=True)
json.dump(ctx, open(DATA/"net/context.json", "w"))
print("ways", len(keep), {k: len(v) for k, v in ctx.items()}); print(ctx["poi"])
exe = SUMO_HOME/"bin/netconvert.exe" if os.name == "nt" else SUMO_HOME/"bin/netconvert"
subprocess.run([str(exe), "--osm-files", str(DATA/"raw/area.osm"), "-o", str(NET), "--lefthand",
    "--type-files", str(SUMO_HOME/"data/typemap/osmNetconvert.typ.xml"),
    "--keep-edges.in-geo-boundary", ",".join(map(str, BBOX)), "--keep-edges.components", "1",
    "--geometry.remove", "--junctions.join", "--junctions.join-dist", "14", "--roundabouts.guess",
    "--tls.guess-signals", "--tls.discard-simple", "--tls.join", "--tls.join-dist", "25", "--tls.default-type", "static",
    "--tls.cycle.time", "90", "--no-turnarounds.except-deadend", "--output.street-names", "--junctions.corner-detail", "4",
    "--keep-edges.by-vclass", "passenger", "--remove-edges.isolated", "--default.junctions.radius", "4",
    "--junctions.right-before-left.speed-threshold", "0", "--check-lane-foes.all", "--opposites.guess", "false"], check=True)
import sumolib
net = sumolib.net.readNet(str(NET))
print("edges", len(net.getEdges()), "junctions", len(net.getNodes()), "tls", len(net.getTrafficLights()))
