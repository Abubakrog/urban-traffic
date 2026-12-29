"""Live control room. Two copies of the city (fixed-time and AI) run side by side on identical traffic, fed by live TfL cameras.
Start:  python server.py   ->  http://localhost:8000"""
from env import *
import json, time, threading, asyncio, multiprocessing as mp, datetime as dt, traceback

def worker(mode, pipe):
    from engine.scenarios import load_static, load_model, Sim, L, SCEN, factors, incident_edges, closure_edge
    import numpy as np
    S, model, s, pend = load_static(), load_model(), None, []
    kinds = {"car": 0, "van": 1, "bus": 2, "lorry": 3, "ambulance": 4}; ty = {}
    def frame(full):
        V = []
        for v in L.vehicle.getIDList():
            k = ty.get(v)
            if k is None: k = ty[v] = kinds.get(L.vehicle.getTypeID(v), 0)
            x, y = L.vehicle.getPosition(v)
            if x > -1e6: V += [int(v[1:]) if v[0] == "v" else -1, round(x * 10), round(y * 10), round(L.vehicle.getAngle(v)), min(99, round(L.vehicle.getSpeed(v) * 5)), k]
        sig = {t: ("G" if q["nxt"] is None else "y") + ("!" if q["hold"] is not None else "") + str(q["cur"]) for t, q in s.tl.items()} if mode == "ai" else {}
        f = dict(t=s.t, veh=V, sig=sig, lights={t: L.trafficlight.getRedYellowGreenState(t) for t in s.tl},
                 ev=[dict(id=e["id"], pos=e["pos"], route=e["route"][e["i"]:], t=s.t - e["t0"], stops=e["stops"], len=e["len"], spd=round(e["spd"] * 2.237)) for e in s.ev.values()],
                 done=[dict(id=e["id"], time=e["time"], stops=e["stops"], len=e["len"]) for e in s.ev_done[-6:]], wave=list(s.green_wave))
        if full:
            r = {e: round(s.speed[e] / s.E[e]["v"], 2) for e in s.mon}
            f.update(kpi=s.kpi(), road={e: [r[e], round(s.occ[e], 2)] for e in s.mon if s.occ[e] > .015}, log=list(s.log)[-25:], diverted=s.diverted,
                     pred={h: {e: round(float(v), 2) for e, v in zip(s.mon, p) if v < .5} for h, p in (s.pred or {}).items()},
                     alerts=[dict(edge=a["edge"], pos=a["pos"], t=s.t - a["t"], full=bool(a.get("full")), lanes=len(a["lanes"]), name=s.ename(a["edge"])) for a in s.alerts.values()],
                     truth=[dict(edge=i["edge"], pos=i["pos"], found=i["found"] is not None) for i in s.incidents.values()], closed=[dict(edge=c["edge"], why=c["why"]) for c in s.closed.values()])
        return json.loads(json.dumps(f, default=float))
    while True:
        try:
            c, a = pipe.recv(); out = None
            if c == "start":
                if s: s.close()
                sc = SCEN[a["key"]]; ty.clear(); s = Sim(mode, a["seed"], a["hour"], a["level"], factors(a["key"], S, a["factors"]), 0, model); pend = incident_edges(S, a["seed"], sc.get("incidents", 0))
                if "closure" in sc: s.close_road(closure_edge(S, sc["closure"]))
                for _ in range(a["warm"]):
                    s.step()
                    if s.t % 60 == 0: pipe.send(("warm", s.t / a["warm"]))
                s.reset_kpi()
            elif c == "step":
                for _ in range(a["n"]):
                    s.step()
                    if pend and s.t % 5 == 0 and s.t - s.k0 > 20:
                        for e in list(pend):
                            if s.add_incident(e, 900, True): pend.remove(e); break
                out = frame(a["full"])
            elif c == "factors": s.factor = np.asarray(a, float)
            elif c == "level": s.level = a
            elif c == "incident": pend.append(a)
            elif c == "close": s.close_road(a)
            elif c == "open": s.open_road(a) if a in s.closed else None
            elif c == "clear":
                for i in s.incidents.values():
                    i["until"] = s.t
                    for v in i["vehs"]:
                        try: L.vehicle.resume(v)
                        except L.TraCIException: pass
                pend.clear()
            elif c == "dispatch": out = s.dispatch(*a)
            elif c == "routes":
                x, y = a["a"], a["b"]; cost = s.costs(); av = s.blocked() - {x, y}; res = []
                pr = {e: float(v) for e, v in zip(s.mon, s.pred[10])} if s.pred else {}
                for p in s.router.alternatives(x, y, cost, 3, av):
                    now = sum(cost[e] for e in p); soon = sum(cost[e] if e not in pr else s.E[e]["len"] / max(.8, min(s.speed[e], pr[e] * s.E[e]["v"]) if pr[e] < .5 else s.speed[e]) + (5 if s.E[e]["tls"] else 0) for e in p); via = {}
                    for e in p:
                        if s.E[e]["name"]: via[s.E[e]["name"]] = via.get(s.E[e]["name"], 0) + s.E[e]["len"]
                    res.append(dict(edges=p, now=now, soon=soon, len=sum(s.E[e]["len"] for e in p), via=sorted(via, key=via.get, reverse=True)[:2]))
                out = sorted(res, key=lambda r: .5 * r["now"] + .5 * r["soon"])
            pipe.send(("ok", out))
        except EOFError: return
        except Exception: traceback.print_exc(); pipe.send(("ok", None))

class Hub:
    """Keeps both worlds on the same simulated second and hands frames to browsers."""
    def __init__(self):
        from engine.scenarios import load_static, SCEN
        self.S, self.SCEN, self.lock = load_static(), SCEN, threading.Lock(); self.frames, self.tick, self.full = {}, 0, {}
        self.speed, self.paused, self.key, self.status, self.series = 4, False, "live", "starting", []; self.live = dict(idx={}, fac=None, sum=dict(n=0, index=1, obs=0), dis=[], at=None, busy=False)
        self.w, self.procs = {}, {}; self.spawn()
    def spawn(self):
        """(Re)start both simulation processes."""
        with self.lock:
            for p in self.procs.values(): p.terminate(); p.join(5)
            for w in self.w.values(): w.close()
            for m in ("fixed", "ai"):
                a, b = mp.Pipe(); p = mp.Process(target=worker, args=(m, b), daemon=True); p.start(); b.close(); self.w[m], self.procs[m] = a, p
    def both(self, c, a=None):
        with self.lock:
            for w in self.w.values(): w.send((c, a))
            out = {}
            for m, w in self.w.items():
                while True:
                    k, v = w.recv()
                    if k == "ok": out[m] = v; break
                    self.status = f"warming up {round(v * 100)}%"
            return out
    def one(self, m, c, a=None):
        with self.lock: self.w[m].send((c, a)); return self.w[m].recv()[1]
    def start(self, key):
        from engine.calibrate import LON
        self.status = "warming up 0%"; self.key = key; now = dt.datetime.now(LON); sc = self.SCEN.get(key) or self.SCEN["peak"]; live = key == "live"; self.series = []; self.full = {}
        self.both("start", dict(key="peak" if live else key, seed=int(time.time()) % 9999 if live else 101, hour=now.hour + now.minute / 60 - .1 if live else sc["hour"], level=self.SCEN["peak"]["level"] if live else sc["level"], warm=420, factors=self.live["fac"] if live else None))
        if live: self.apply_disruptions()
        self.hour0 = now.hour + now.minute / 60 - .1 if live else sc["hour"]; self.status = "running"
    def apply_disruptions(self):
        from engine.scenarios import near
        for d in self.live["dis"]:
            if d.get("closed"): self.both("close", near(self.S, d["lon"], d["lat"]))
    def loop(self):
        while True:
            try: self.step()
            except Exception:                         # a simulation died (usually out of memory): start both again rather than freeze
                traceback.print_exc(); print("restarting the simulations", flush=True); self.status = "warming up 0%"; time.sleep(1)
                try: self.spawn(); self.start(self.key)
                except Exception: traceback.print_exc(); self.status = "failed"
    def step(self):
        t0 = time.time()
        if self.status == "failed" or not all(p.is_alive() for p in self.procs.values()): raise RuntimeError("a simulation process stopped")
        if self.status == "running" and not self.paused:
            n = max(1, round(self.speed / 4)); self.tick += 1; full = self.tick % 6 == 1; f = self.both("step", dict(n=n, full=full))
            if f["ai"] and f["fixed"]:
                if full:
                    self.full = {m: {k: v for k, v in f[m].items() if k not in ("veh", "lights")} for m in f}
                    self.series.append([f["ai"]["t"], *[round(f[m]["kpi"][k], 1) for k in ("jam", "speed", "tts") for m in ("fixed", "ai")]]); self.series = self.series[-600:]
                self.frames = f
        time.sleep(max(.01, max(1, round(self.speed / 4)) / self.speed - (time.time() - t0)))
    def cameras_loop(self):
        from engine.vision import Vision, cameras, disruptions
        from engine.calibrate import Calibrator
        self.cams = cameras(); self.cal = Calibrator(self.S, self.cams); V = Vision(); self.refresh()
        while True:
            try:
                self.live["dis"] = disruptions(); self.live["busy"] = True; r = V.cycle(self.cams); self.live["busy"] = False; self.live["at"] = time.time(); print("cameras:", len(r), "new clips")
                self.refresh()
                if self.key == "live" and self.status == "running": self.both("factors", self.live["fac"])
            except Exception: traceback.print_exc(); self.live["busy"] = False
            time.sleep(100)
    def refresh(self): i, f, s = self.cal.update(); self.live.update(idx=i, fac=f.tolist(), sum=s)

def build(hub):
    from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Body, HTTPException
    from fastapi.responses import FileResponse
    from fastapi.staticfiles import StaticFiles
    from fastapi.middleware.gzip import GZipMiddleware
    from engine.scenarios import near, xy, flows, SCEN
    from starlette.concurrency import run_in_threadpool as bg
    import re
    app = FastAPI(); app.add_middleware(GZipMiddleware, minimum_size=2000); S, E = hub.S, hub.S["E"]
    def edge(e):
        if e not in E: raise HTTPException(400, "unknown road")
        return e
    @app.middleware("http")
    async def fresh(req, nxt):
        r = await nxt(req); r.headers.setdefault("Cache-Control", "no-cache"); return r
    @app.get("/api/city")
    def city():
        ctx = json.load(open(DATA/"net/context.json")); P = lambda l: [[round(q, 1) for q in xy(S, *p)] for p in l]; _, f = flows()
        rep = lambda n: json.load(open(DATA/f"net/{n}.json")) if (DATA/f"net/{n}.json").exists() else None
        hf = DATA/"net/heads.json"                 # stop-line position and link numbers of every signalled lane
        if not hf.exists():
            from engine.scenarios import sumolib, NET
            H = {}
            for t in sumolib.net.readNet(str(NET)).getTrafficLights():
                lanes = {}
                for a, _, i in t.getConnections(): lanes.setdefault(a.getID(), [*[round(q, 1) for q in a.getShape()[-1]], []])[2].append(i)
                H[t.getID()] = list(lanes.values())
            json.dump(H, open(hf, "w"))
        tls = json.load(open(hf))
        poi = [dict(kind=p["kind"], name=p["name"], x=xy(S, p["lon"], p["lat"])[0], y=xy(S, p["lon"], p["lat"])[1], edge=near(S, p["lon"], p["lat"])) for p in ctx["poi"] if p["kind"] in ("hospital", "fire") and ("Emergency" in p["name"] or p["kind"] == "fire")]
        demand = json.load(open(DATA/"net/demand.json"))
        return dict(bbox=S["bbox"], edges={i: dict(s=e["shape"], n=e["name"], t=e["type"].split("_")[0], l=e["lanes"], m=int(e["major"]), len=round(e["len"]), sig=e["tls"]) for i, e in E.items() if e["car"]}, tls=tls,
            water=[P(w) for w in ctx["water"]], park=[P(w) for w in ctx["park"]], rail=[P(w) for w in ctx["rail"]], poi=poi, scen={k: dict(name=v["name"], note=v["note"]) for k, v in SCEN.items()},
            bench=rep("benchmark"), forecast=rep("forecast_report"), demand=dict(points=len(demand["counts"]), geh=demand["geh5"], hourly=demand["hourly"]))
    @app.get("/api/cameras")
    def cams():
        return dict(cams=[{k: v for k, v in c.items() if k != "edges"} | dict(edges=c.get("edges"), obs=hub.live["idx"].get(c["id"])) for c in getattr(hub, "cams", [])], sum=hub.live["sum"], at=hub.live["at"], busy=hub.live["busy"], disruptions=[d | dict(zip("xy", xy(S, d["lon"], d["lat"]))) for d in hub.live["dis"]])
    def vf(i, ext):
        if not re.fullmatch(r"[\d.]+", i) or not (DATA/f"vision/{i}.{ext}").exists(): raise HTTPException(404)
        return FileResponse(DATA/f"vision/{i}.{ext}", headers={"Cache-Control": "no-cache"})
    @app.get("/api/clip/{i}")
    def clip(i: str): return vf(i, "mp4")
    @app.get("/api/tracks/{i}")
    def tracks(i: str): return vf(i, "json")
    @app.post("/api/do")
    async def do(b: dict = Body(...)):
        c = b.get("cmd")
        if c == "speed": hub.speed = min(12, max(1, float(b["v"])))
        elif c == "pause": hub.paused = bool(b["v"])
        elif c == "scenario":
            if b["key"] != "live" and b["key"] not in SCEN: raise HTTPException(400)
            if hub.status == "running": hub.status = "warming up 0%"; threading.Thread(target=hub.start, args=(b["key"],), daemon=True).start()
        elif hub.status != "running": raise HTTPException(409, "The city is still warming up")
        elif c in ("incident", "close", "open"): await bg(hub.both, c, edge(b["edge"]))
        elif c == "clear": await bg(hub.both, "clear")
        elif c == "dispatch": return dict(ok=any((await bg(hub.both, "dispatch", (edge(b["a"]), edge(b["b"])))).values()))
        elif c == "routes": return await bg(hub.one, "ai", "routes", dict(a=edge(b["a"]), b=edge(b["b"])))
        else: raise HTTPException(400, "unknown command")
        return dict(ok=True)
    @app.websocket("/ws")
    async def ws(w: WebSocket):
        await w.accept(); view = "ai"; last = lastf = None
        async def rx():
            nonlocal view, last, lastf
            async for m in w.iter_text():
                if m in ("ai", "fixed"): view = m; last = lastf = None
        task = asyncio.create_task(rx())
        try:
            while not task.done():
                f = hub.frames; out = dict(status=hub.status, key=hub.key, speed=hub.speed, paused=hub.paused, hour=getattr(hub, "hour0", 0))
                if f and hub.status == "running" and f is not last:
                    last = f; o = "fixed" if view == "ai" else "ai"; out.update(view=view, f={k: f[view][k] for k in ("t", "veh", "sig", "lights", "ev", "done", "wave")}, other=dict(ev=f[o]["ev"], done=f[o]["done"]))
                    if hub.full and hub.full is not lastf: lastf = hub.full; out.update(full=hub.full[view], kpi={m: hub.full[m]["kpi"] for m in hub.full}, series=hub.series[-240:], ailog=hub.full["ai"]["log"])
                    await w.send_text(json.dumps(out, separators=(",", ":")))
                elif hub.status != "running" or hub.paused: await w.send_text(json.dumps(out)); await asyncio.sleep(.3)
                await asyncio.sleep(.05)
        except (WebSocketDisconnect, RuntimeError): pass      # browser went away
        except Exception: traceback.print_exc()
        finally: task.cancel()
    app.mount("/", StaticFiles(directory=ROOT/"web", html=True)); return app

if __name__ == "__main__":
    import uvicorn
    hub = Hub(); threading.Thread(target=hub.cameras_loop, daemon=True).start()
    def boot():
        for _ in range(100):
            if hub.live["fac"]: break
            time.sleep(.2)
        try: hub.start("live")
        except Exception: traceback.print_exc(); hub.status = "failed"
        hub.loop()
    threading.Thread(target=boot, daemon=True).start()
    uvicorn.run(build(hub), host="127.0.0.1", port=int(os.environ.get("PORT", 8000)), log_level="warning", ws_ping_interval=None)   # local only: a busy PC must not count as a lost connection
