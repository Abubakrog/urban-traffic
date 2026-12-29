"""One simulated city. mode="fixed": tuned fixed-time signals. mode="ai": coordinated adaptive control, detection, diversion, green waves."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from env import *
import html, json, heapq, collections, numpy as np, sumolib, pickle
import libsumo as L

TYPES = [("car", .74, dict(vClass="passenger")), ("van", .16, dict(vClass="delivery", length="6", accel="2.2")),
         ("bus", .05, dict(vClass="bus", length="11", accel="1.3", guiShape="bus")), ("lorry", .05, dict(vClass="truck", length="8.5", accel="1.3"))]
MIN_G, YEL, RED, MAX_RED = 7, 3, 1, 110
P = dict(mult=1.15, add=1.6, soft=10, appr=.45, down=.35, fill=.8, red=.12)      # controller tuning (see pipeline/tune_controller notes in README)
SAMPLE = 30         # seconds between forecast samples

def load_static():
    """Network facts shared by every process (cached, since parsing the XML is slow)."""
    f = DATA/"net/static.pkl"
    if f.exists() and f.stat().st_mtime > NET.stat().st_mtime: return pickle.load(open(f, "rb"))
    net = sumolib.net.readNet(str(NET)); E = {}
    for e in net.getEdges():
        t = e.getType().replace("highway.", "")
        E[e.getID()] = dict(len=e.getLength(), v=e.getSpeed(), lanes=e.getLaneNumber(), type=t, name=html.unescape(e.getName() or ""), major=t.split("_")[0] in ("trunk", "primary", "secondary", "tertiary"),
            shape=[(round(x, 1), round(y, 1)) for x, y in e.getShape()], out=[o.getID() for o in e.getOutgoing() if any(c.getFromLane().allows("passenger") and c.getToLane().allows("passenger") and (not c._allowed or "passenger" in c._allowed) for c in e.getOutgoing()[o])],
            tls=e.getTLS().getID() if e.getTLS() else None, a=e.getFromNode().getID(), b=e.getToNode().getID(), car=e.allows("passenger"))
    for i, e in E.items(): e["in"] = []
    for i, e in E.items():
        for o in e["out"]: E[o]["in"].append(i)
    nodes = {n.getID(): n.getCoord() for n in net.getNodes()}
    tls = {t.getID(): [float(np.mean([net.getEdge(c[0].getEdge().getID()).getToNode().getCoord()[k] for c in t.getConnections()])) for k in (0, 1)] for t in net.getTrafficLights()}
    S = dict(E=E, nodes=nodes, tls=tls, bbox=net.getBoundary(), offset=net.getLocationOffset(), proj=net.getGeoProj().srs)
    pickle.dump(S, open(f, "wb")); return S

class Trees:
    """Gradient-boosted trees evaluated with numpy only."""
    def __init__(self, d): self.__dict__.update(d)
    def predict(self, X):
        n = np.repeat(self.root[None], len(X), 0); r = np.arange(len(X))[:, None]
        for _ in range(self.depth + 1): n = np.where(X[r, self.feat[n]] <= self.thr[n], self.left[n], self.right[n])
        return self.base + self.val[n].sum(1)
def load_model():
    f = ROOT/"models/forecast.pkl"; return {h: Trees(d) for h, d in pickle.load(open(f, "rb")).items()} if f.exists() else None

class Router:
    def __init__(self, E): self.E = E
    def path(self, a, b, cost, avoid=()):
        E, best, pq, prev = self.E, {a: 0.0}, [(0.0, a)], {}
        while pq:
            c, e = heapq.heappop(pq)
            if e == b:
                p = [b]
                while p[-1] in prev: p.append(prev[p[-1]])
                return p[::-1], c
            if c > best[e]: continue
            for o in E[e]["out"]:
                if o in avoid or not E[o]["car"]: continue
                n = c + cost[o]
                if n < best.get(o, 1e18): best[o], prev[o] = n, e; heapq.heappush(pq, (n, o))
        return None, None
    def alternatives(self, a, b, cost, k=3, avoid=()):
        """Penalty method: repeatedly penalise edges already used so that alternatives are genuinely different."""
        c, res = dict(cost), []
        for _ in range(k * 3):
            p, _x = self.path(a, b, c, avoid)
            if not p: break
            s = set(p)
            if all(sum(self.E[e]["len"] for e in s & set(q)) < .72 * sum(self.E[e]["len"] for e in s) for q in res): res.append(p)
            if len(res) == k: break
            for e in p: c[e] = c[e] * 1.45 + 2
        return res

class Sim:
    def __init__(self, mode="ai", seed=1, hour=17.0, level=1.0, factors=None, warm=0, model=None):
        self.S = load_static(); self.E = self.S["E"]; self.mode, self.seed = mode, seed; self.router = Router(self.E)
        d = json.load(open(DATA/"net/demand.json")); self.hourly = np.array(d["hourly"]); self.routes = [r["edges"] for r in d["routes"]]
        self.daily = np.array([r["daily"] for r in d["routes"]]); self.level = level; self.hour0 = hour
        self.factor = np.ones(len(self.routes)) if factors is None else np.asarray(factors, float)
        exe = SUMO_HOME/"bin"/("sumo.exe" if os.name == "nt" else "sumo")
        L.start([str(exe), "-n", str(NET), "-a", f"{DATA/'net/tls_webster.add.xml'},{DATA/'net/tls_offsets.add.xml'},{DATA/'net/ambulance.add.xml'}", "--step-length", "1", "--time-to-teleport", "240", "--time-to-teleport.highways", "0",
                 "--no-step-log", "--no-warnings", "--seed", str(seed), "--max-depart-delay", "-1", "--device.rerouting.probability", ".3", "--device.rerouting.period", "150",
                 "--device.rerouting.adaptation-interval", "10", "--device.rerouting.adaptation-steps", "18", "--ignore-junction-blocker", "20", "--default.speeddev", "0.1", "--xml-validation", "never", "--xml-validation.net", "never"])
        for n, _, p in TYPES:
            L.vehicletype.copy("DEFAULT_VEHTYPE", n); L.vehicletype.setVehicleClass(n, p["vClass"])
            if "length" in p: L.vehicletype.setLength(n, float(p["length"]))
            if "accel" in p: L.vehicletype.setAccel(n, float(p["accel"]))
            L.vehicletype.setParameter(n, "jmIgnoreKeepClearTime", "-1")
        for i, r in enumerate(self.routes): L.route.add(f"r{i}", r)
        self.t = 0; self.nveh = 0; self.tts = 0.0; self.arrived = 0; self.born = {}; self.jt = collections.deque(maxlen=400); self.jt_sum = 0.0; self.teleports = 0
        self.ff = np.array([sum(self.E[e]["len"] / self.E[e]["v"] for e in r) for r in self.routes]); self.delay_sum = 0.0
        self.mon = [i for i, e in self.E.items() if e["major"] and e["len"] > 35 and e["car"]]; self.midx = {e: k for k, e in enumerate(self.mon)}
        self.speed = {e: self.E[e]["v"] for e in self.E}; self.occ = {e: 0.0 for e in self.E}; self.active = set()
        self.hist = collections.deque(maxlen=12); self.pred = None; self.model = model
        self.incidents, self.alerts, self.log, self.suspect = {}, {}, collections.deque(maxlen=60), {}
        self.ev, self.ev_done, self.green_wave, self.diverted = {}, [], {}, 0; self.closed = {}
        self._tls_setup()
        for _ in range(warm): self.step()
        self.reset_kpi()

    def reset_kpi(self): self.tts = 0.0; self.arrived = 0; self.jt_sum = 0.0; self.delay_sum = 0.0; self.k0 = self.t; self.jt.clear(); self.teleports = 0; self.halt_s = 0.0
    def say(self, kind, msg, **k): self.log.append(dict(t=self.t, kind=kind, msg=msg, **k))
    def ename(self, e): return self.E[e]["name"] or "unnamed road"

    # ---------------------------------------------------------------- signals
    def _tls_setup(self):
        self.tl = {}
        for t in L.trafficlight.getIDList():
            links = L.trafficlight.getControlledLinks(t); prog = L.trafficlight.getAllProgramLogics(t); cur = L.trafficlight.getProgram(t)
            ph = next(p for p in prog if p.programID == cur).phases
            G = [p.state for p in ph if ("G" in p.state or "g" in p.state) and "y" not in p.state and p.duration >= 5]
            G = list(dict.fromkeys(G))
            lk = [[(a, b) for a, b, _ in g] for g in links]; inl = sorted({a for g in lk for a, _ in g})
            serve = [[(i, a, b) for i, g in enumerate(lk) if s[i] in "Gg" for a, b in g] for s in G]
            self.tl[t] = dict(G=G, serve=serve, lk=lk, lanes=inl, cur=0, since=0, nxt=None, sw=None, last=[0] * len(G), hold=None, was=False)
            if self.mode == "ai" and len(G) > 1: L.trafficlight.setRedYellowGreenState(t, G[0])
        self.edge_of = lambda lane: lane.rsplit("_", 1)[0]
        # detection zones: OSM splits approaches into slivers, so each zone follows the lane ~100 m up- or downstream
        fwd, back = {}, collections.defaultdict(list); ln = L.lane.getLength
        for l in L.lane.getIDList():
            if l[0] != ":": fwd[l] = [k[0] for k in L.lane.getLinks(l)]
        for a, bs in fwd.items():
            for b in bs: back[b].append(a)
        def zone(l, nxt, reach=100):
            z, todo = {l}, [(l, ln(l))]
            while todo:
                a, d = todo.pop()
                if d >= reach: continue
                for b in nxt.get(a, []):
                    if b not in z and self.E[self.edge_of(b)]["major"] >= self.E[self.edge_of(l)]["major"] and (b not in heads or nxt is fwd): z.add(b); todo.append((b, d + ln(b)))
            return list(z)
        heads = {a for t in self.tl.values() for g in t["lk"] for a, _ in g}; outs = {b for t in self.tl.values() for g in t["lk"] for _, b in g}
        self.zin = {l: zone(l, back) for l in heads}; self.zout = {l: zone(l, fwd, 45) for l in outs}
        self.zl = sorted({l for z in (*self.zin.values(), *self.zout.values()) for l in z})
        self.cap = {b: max(1.0, sum(ln(l) for l in z) / 7.5) for b, z in self.zout.items()}

    def _control(self):
        q, n = {}, {}; lh, ln = L.lane.getLastStepHaltingNumber, L.lane.getLastStepVehicleNumber
        for l in self.zl: n[l] = ln(l); q[l] = lh(l) if n[l] else 0
        qi = {a: sum(q[l] for l in z) for a, z in self.zin.items()}; ni = {a: sum(n[l] for l in z) for a, z in self.zin.items()}
        no = {b: sum(n[l] for l in z) for b, z in self.zout.items()}; qo = {b: sum(q[l] for l in z) for b, z in self.zout.items()}
        for tid, s in self.tl.items():
            if len(s["G"]) < 2: continue
            if s["nxt"] is not None:                                     # mid-transition: amber -> all-red -> next green
                k = self.t - s["sw"]
                if k == YEL: L.trafficlight.setRedYellowGreenState(tid, "".join("r" if a in "yr" else a for a in s["mid"]))
                if k >= YEL + RED: s.update(cur=s["nxt"], nxt=None, since=self.t); L.trafficlight.setRedYellowGreenState(tid, s["G"][s["cur"]])
                continue
            s["last"][s["cur"]] = self.t; age = self.t - s["since"]; want = None
            if s["hold"] is not None:                                    # emergency green wave
                want = s["hold"]
                if want == s["cur"] or age < 3: continue
            elif age >= MIN_G:
                S_ = []
                for g, links in enumerate(s["serve"]):
                    up, down = {}, {}
                    for i, a, b in links:
                        fill = no[b] / self.cap[b] + (.12 if self.edge_of(b) in self.risk else 0)   # forecast jam downstream -> hold back earlier
                        if fill > P['fill']: continue                            # never push traffic into a full road (stops spillback)
                        w = 1.0 if s["G"][g][i] == "G" else .55
                        up[a] = max(up.get(a, 0), w * (qi[a] + P['appr'] * (ni[a] - qi[a])) * (1 - .5 * fill)); down[b] = qo[b]
                    red = self.t - s["last"][g]
                    S_.append(sum(up.values()) - P['down'] * sum(down.values()) / max(1, len(down)) * 1.0 + (max(0, red - 45) * P['red'] if up and sum(up.values()) > 0 else 0))
                    if red > MAX_RED and sum(qi[a] for a in up): S_[-1] += 100
                best = int(np.argmax(S_)); cur = s["cur"]
                if best != cur and S_[best] > S_[cur] * P['mult'] + P['add'] and (S_[cur] < 1 or age >= P['soft']): want = best
            if want is not None and want != s["cur"]:
                a, b = s["G"][s["cur"]], s["G"][want]; s["mid"] = "".join("y" if x in "Gg" and y not in "Gg" else (x if x in "Gg" else "r") for x, y in zip(a, b))
                if "y" in s["mid"]: L.trafficlight.setRedYellowGreenState(tid, s["mid"]); s.update(nxt=want, sw=self.t)
                else: s.update(cur=want, since=self.t); L.trafficlight.setRedYellowGreenState(tid, b)

    def _emergency(self):
        holds = {}
        for vid, e in list(self.ev.items()):
            try: road, spd = L.vehicle.getRoadID(vid), L.vehicle.getSpeed(vid)
            except L.TraCIException:
                if vid not in L.simulation.getPendingVehicles() and self.t - e["t0"] > 3:
                    del self.ev[vid]
                continue
            if not road: continue
            e["pos"] = L.vehicle.getPosition(vid); e["stops"] += spd < .5 and e["spd"] >= .5; e["spd"] = spd; e["i"] = L.vehicle.getRouteIndex(vid)
            self._pull_aside(vid, road, spd, e)
            if self.mode != "ai": continue
            for tid, link, dist, _ in L.vehicle.getNextTLS(vid)[:4]:
                s = self.tl.get(tid)
                if not s: continue
                lane = s["lk"][link][0][0] if s["lk"][link] else None
                queue = L.lane.getLastStepHaltingNumber(lane) if lane else 0
                if dist / 11 < 14 + 2.2 * queue:                        # longer queue -> clear it earlier
                    g = [k for k, st in enumerate(s["G"]) if st[link] == "G"] or [k for k, st in enumerate(s["G"]) if st[link] == "g"]
                    if g:                                               # prefer the phase that also releases whoever shares the ambulance's lane
                        same = [k for k, x in enumerate(s["lk"]) if x and x[0][0] == lane]
                        best = max(g, key=lambda k: (sum(s["G"][k][j] in "Gg" for j in same), k == s["cur"]))
                        if self.t < s.get("rest", 0): continue
                        s["held"] = s.get("held", 0) + 1
                        if s["held"] > 50: s["held"] = 0; s["rest"] = self.t + 25; continue      # never freeze a junction: let cross traffic through
                        holds.setdefault(tid, best)
            if self.t % 20 == 0 and not road.startswith(":"):            # keep re-planning on live speeds
                live = self.costs(True); p, c = self.router.path(road, e["to"], live, avoid=self.blocked())
                rem = sum(live[x] for x in e["route"][e["i"]:])
                if p and c < rem * .8:
                    try: L.vehicle.setRoute(vid, p); e["route"] = p; e["i"] = 0; self.say("ev", "Ambulance re-routed around slower traffic")
                    except L.TraCIException: pass
        for tid, s in self.tl.items():
            s["hold"] = holds.get(tid)
            if tid not in holds and self.t >= s.get("rest", 0): s["held"] = 0
        self.green_wave = holds

    def _pull_aside(self, vid, road, spd, e):
        """Blue lights, in both modes: slower drivers ahead, standing or moving, let the ambulance past, one vehicle every 2 s."""
        if spd > 9 or road[0] == ":" or self.t - e.get("sq", -9) < 2: return
        ld = L.vehicle.getLeader(vid, 25)
        if not ld or not ld[0] or ld[0] in self.ev or ld[1] > 5 + spd: return
        lane = L.vehicle.getLaneID(vid)
        if L.vehicle.getLaneID(ld[0]) != lane or L.vehicle.getSpeed(ld[0]) > 9: return
        front = L.vehicle.getLanePosition(ld[0]); back = front - L.vehicle.getLength(vid) - 1.5
        if back < .5: return
        try: L.vehicle.moveTo(ld[0], lane, back); L.vehicle.moveTo(vid, lane, front); e["sq"] = self.t
        except L.TraCIException: pass

    # ---------------------------------------------------------------- state
    def costs(self, ev=False):
        # a road's cost is its live travel time; empty roads fall back to free flow
        return {e: d["len"] / (max(4.0, self.speed[e] * 1.2) if ev else max(.8, self.speed[e])) + (1.5 if d["tls"] and ev else 5 if d["tls"] else 0) + (0 if d["major"] else d["len"] * (.05 if ev else .02)) for e, d in self.E.items()}
    def blocked(self): return set(self.closed) | {a["edge"] for a in self.alerts.values() if a.get("full")}

    def _measure(self):
        now = set(); gs, gn = L.edge.getLastStepMeanSpeed, L.edge.getLastStepVehicleNumber
        for e, d in self.E.items():
            k = gn(e)
            self.occ[e] = .7 * self.occ[e] + .3 * k * 7.5 / (d["len"] * d["lanes"])
            v = gs(e) if k else d["v"]; self.speed[e] = .8 * self.speed[e] + .2 * min(v, d["v"])

    def _sample(self):
        x = np.array([[self.speed[e] / self.E[e]["v"], self.occ[e]] for e in self.mon], np.float32); self.hist.append(x)

    def features(self):
        """Per-road features: now, trend, upstream and downstream state, plus static road facts and demand level."""
        if not hasattr(self, "_nb"):
            pick = lambda l: [self.midx[k] for k in l if k in self.midx]
            self._nb = [(pick(self.E[e]["in"]), pick(self.E[e]["out"]), pick([k for u in self.E[e]["in"] for k in self.E[u]["in"]]), pick([k for u in self.E[e]["out"] for k in self.E[u]["out"]])) for e in self.mon]
            self._st = np.array([[self.E[e]["len"], self.E[e]["lanes"], self.E[e]["v"], self.E[e]["tls"] is not None, len(self.E[e]["in"])] for e in self.mon], np.float32)
        H = list(self.hist); a = H[-1]; b = H[max(0, len(H) - 3)]; c = H[0]; m = np.mean(H, 0)
        nb = np.array([[v for g in n for v in ((a[g].mean(0) if g else a[k]))] for k, n in enumerate(self._nb)], np.float32)
        g = np.tile([a[:, 0].mean(), a[:, 1].mean(), self.rate_now() / 10000], (len(a), 1))
        return np.hstack([a, a - b, a - c, m, nb, self._st, g]).astype(np.float32)

    def rate_now(self): 
        h = (self.hour0 + self.t / 3600) % 24; i = int(h); f = h - i
        return float((self.daily * self.factor).sum() * self.level * (self.hourly[i] * (1 - f) + self.hourly[(i + 1) % 24] * f))

    # ---------------------------------------------------------------- incidents
    def add_incident(self, edge=None, dur=900, full=False, rng=None):
        """Ground truth: vehicles break down mid-road. The detector is never told."""
        rng = rng or np.random.default_rng(self.t)
        cand = [edge] if edge else [e for e in self.mon if self.E[e]["len"] > 90 and L.edge.getLastStepVehicleNumber(e) >= 3 and e not in self.closed]
        for e in rng.permutation(cand):
            d, vs = self.E[e], []
            for ln in range(d["lanes"] if full else max(1, d["lanes"] - 1)):
                c = [v for v in L.lane.getLastStepVehicleIDs(f"{e}_{ln}") if not v.startswith("ev") and L.vehicle.getLanePosition(v) < d["len"] * .55]
                if c: vs.append((c[-1], ln, min(d["len"] * .7, L.vehicle.getLanePosition(c[-1]) + 30)))
            if not vs: continue
            ok = []
            for v, ln, pos in vs:
                try: L.vehicle.setStop(v, e, pos, ln, dur); ok.append(v); L.vehicle.setColor(v, (255, 0, 0, 255))
                except L.TraCIException: pass
            if ok:
                i = f"i{self.t}"; self.incidents[i] = dict(id=i, edge=e, t0=self.t, until=self.t + dur, vehs=ok, full=full, found=None, pos=L.vehicle.getPosition(ok[0])); return self.incidents[i]
        return None

    def close_road(self, edge, dur=1e9, why="Road closed"):
        """Planned/reported closure (e.g. from the TfL disruption feed): both worlds know about it."""
        for ln in range(self.E[edge]["lanes"]): L.lane.setDisallowed(f"{edge}_{ln}", ["all"])
        self.closed[edge] = dict(edge=edge, until=self.t + dur, why=why)
        for v in L.vehicle.getIDList():
            if edge in L.vehicle.getRoute(v)[max(0, L.vehicle.getRouteIndex(v)):]:
                try: L.vehicle.rerouteTraveltime(v, True)
                except L.TraCIException: pass
        self.say("closure", f"{self.ename(edge)}: {why}", edge=edge)
    def open_road(self, edge):
        for ln in range(self.E[edge]["lanes"]): L.lane.setAllowed(f"{edge}_{ln}", ["passenger", "delivery", "bus", "truck", "emergency", "taxi", "motorcycle"])
        self.closed.pop(edge, None); self.say("clear", f"{self.ename(edge)} reopened", edge=edge)

    def _detect(self):
        """Blockage signature a camera or loop can see: a standing queue whose front is well short of the stop line, with clear road ahead."""
        seen = set()
        for e in self.mon:
            d = self.E[e]
            if self.occ[e] < .04 or d["len"] < 60: continue
            for ln in range(d["lanes"]):
                lane = f"{e}_{ln}"
                if not L.lane.getLastStepHaltingNumber(lane): continue
                vs = [(L.vehicle.getLanePosition(v), L.vehicle.getSpeed(v), v) for v in L.lane.getLastStepVehicleIDs(lane)]
                p, s, v = max(vs, key=lambda a: a[0]); 
                if s > .1:                                              # leader moving: look for a standing vehicle with a >25 m gap ahead
                    vs.sort(reverse=True); hit = next(((q, u) for (o, os_, _), (q, qs, u) in zip(vs, vs[1:]) if qs < .1 and o - q > 25), None)
                    if not hit: continue
                    p, v = hit
                if d["len"] - p < 22 or v.startswith("ev"): continue
                seen.add(lane); f = self.suspect.get(lane)
                if not f or f[0] != v: self.suspect[lane] = (v, self.t)
                elif self.t - f[1] >= 45: self._alert(e, ln, v, f[1])
        for l in [l for l in self.suspect if l not in seen]: del self.suspect[l]
        for k, a in list(self.alerts.items()):
            if self.t - a["seen"] > 40:
                del self.alerts[k]; self.say("clear", f"{self.ename(a['edge'])} is moving again", edge=a["edge"])
    def _alert(self, e, ln, v, since):
        a = self.alerts.get(e)
        if not a:
            a = self.alerts[e] = dict(edge=e, t=self.t, since=since, lanes=set(), pos=L.vehicle.getPosition(v), seen=self.t, true=None)
            for i in self.incidents.values():
                if i["edge"] == e and i["found"] is None: i["found"] = self.t; a["true"] = i["id"]
            self.fp = getattr(self, "fp", 0) + (a["true"] is None and not any(i["edge"] == e for i in self.incidents.values()))
            self.say("incident", f"Blockage detected on {self.ename(e)}", edge=e, delay=self.t - since)
        a["seen"] = self.t; a["lanes"].add(ln); a["full"] = len(a["lanes"]) >= self.E[e]["lanes"]

    def _divert(self):
        """Capacity-aware diversion: each diverted driver makes its new route look slower, so the detour spreads out instead of moving the jam."""
        bad = {e: (len(a["lanes"]) / self.E[e]["lanes"]) for e, a in self.alerts.items()}
        if not bad: return
        cost = self.costs()
        for e, share in bad.items(): cost[e] += 900 if share >= 1 else 150 * share
        n = 0
        for e in list(cost):
            if self.occ[e] > .5 or e in self.risk: cost[e] *= 1.6                           # neighbouring roads that are busy, or forecast to be, are off the menu
        for v in L.vehicle.getIDList():
            if n >= 25: break
            if v.startswith("ev") or v in self.told: continue
            i = L.vehicle.getRouteIndex(v)
            if i < 0: continue
            r = L.vehicle.getRoute(v)[i:]; hit = next((e for e in r[1:14] if e in bad), None)
            if not hit: continue
            self.told.add(v)
            if hash((v, self.seed)) % 100 >= 70: continue                  # not every driver follows advice
            old = sum(cost[e] for e in r); p, c = self.router.path(r[0], r[-1], cost)
            if p and c < old * .9:
                try: L.vehicle.setRoute(v, p)
                except L.TraCIException: continue
                n += 1; self.diverted += 1
                for e in p:
                    if e not in r: cost[e] += 2.2 * 60 / max(60, self.E[e]["len"] * self.E[e]["lanes"])
        if n: self.say("divert", f"{n} drivers sent on spread-out detours")

    # ---------------------------------------------------------------- emergency
    def dispatch(self, a, b, tag=""):
        self.nev = getattr(self, "nev", 0) + 1; vid = f"ev{self.nev}{tag}"       # same number in both cities, so trips pair up
        ff = {e: d["len"] / d["v"] for e, d in self.E.items()}
        if a in self.closed or b in self.closed: return None
        p, _ = self.router.path(a, b, self.costs(True) if self.mode == "ai" else ff, avoid=self.blocked() if self.mode == "ai" else set(self.closed))
        if not p: return None
        try: L.route.add(vid, p); L.vehicle.add(vid, vid, typeID="ambulance", departLane="free", departPos="free", departSpeed="0")
        except L.TraCIException as ex: self.say("ev", "Ambulance could not start from that road"); print("dispatch failed:", ex); return None
        self.ev[vid] = dict(id=vid, t0=self.t, to=b, route=p, i=0, stops=0, spd=1, pos=self.E[a]["shape"][0], ff=sum(ff[e] for e in p), len=sum(self.E[e]["len"] for e in p)); 
        self.say("ev", f"Ambulance dispatched, {self.ev[vid]['len']/1000:.1f} km"); return vid

    # ---------------------------------------------------------------- main loop
    def step(self):
        rng = np.random.default_rng((self.seed, self.t)); w = self.daily * self.factor; k = rng.poisson(self.rate_now() / 3600)
        if k:
            if getattr(self, "_wf", None) is not self.factor: self._wf, self._p = self.factor, np.cumsum(w / w.sum())
            for r in np.searchsorted(self._p, rng.random(k)):
                ty = TYPES[int(np.searchsorted(np.cumsum([x[1] for x in TYPES]), rng.random()))][0]; v = f"v{self.nveh}"; self.nveh += 1
                try: L.vehicle.add(v, f"r{int(r)}", typeID=ty, departLane="best", departSpeed="max"); self.born[v] = (self.t, int(r))
                except L.TraCIException: pass
        L.simulationStep(); self.t += 1
        for v in L.simulation.getArrivedIDList():
            if v in self.ev:
                e = self.ev.pop(v); e["time"] = self.t - e["t0"]; self.ev_done.append(e); self.say("ev", f"Ambulance arrived in {e['time']//60} min {e['time']%60:02d} s"); continue
            if v in self.born: t0, r = self.born.pop(v); self.arrived += 1; self.jt.append(self.t - t0); self.jt_sum += self.t - t0; self.delay_sum += max(0, self.t - t0 - self.ff[r])
        self.teleports += L.simulation.getStartingTeleportNumber(); self.tts += len(self.born)      # queued-to-enter vehicles count too
        if self.t % 5 == 0: self._measure()
        if self.t % SAMPLE == 0: self._sample()
        if self.ev: self._emergency()
        elif self.green_wave: 
            self.green_wave = {}
            for s in self.tl.values(): s["hold"] = None
        if self.mode == "ai":
            self._control()
            if self.t % 5 == 0: self._detect()
            if self.t % 10 == 0 and self.alerts: self._divert()
            if not self.alerts and self.told: self.told = set()
            if self.model and self.t % SAMPLE == 0 and len(self.hist) > 3: F = self.features(); self.pred = {h: np.clip(m.predict(F), 0, 1) for h, m in self.model.items()}; self.risk = {e for e, v in zip(self.mon, self.pred[10]) if v < .35}
        for i in [i for i, x in self.incidents.items() if x["until"] < self.t]: del self.incidents[i]
        for e in [e for e, x in self.closed.items() if x["until"] < self.t]: self.open_road(e)
    told = set(); risk = set()

    def kpi(self):
        dt_ = max(1, self.t - self.k0); m = self.mon; r = np.array([self.speed[e] / self.E[e]["v"] for e in m]); o = np.array([self.occ[e] for e in m])
        run = L.vehicle.getIDCount()
        return dict(t=self.t, running=run, waiting=max(0, len(self.born) - run), arrived=self.arrived, jt=float(np.mean(self.jt)) if self.jt else 0, tts=self.tts / 3600, delay=self.delay_sum / max(1, self.arrived),
                    speed=float(np.average(r * [self.E[e]["v"] for e in m], weights=o + 1e-3) * 2.23694), jam=int(((r < .35) & (o > .15)).sum()), flow=self.arrived * 3600 / dt_, teleports=self.teleports, rate=self.rate_now())
    def close(self): L.close()
