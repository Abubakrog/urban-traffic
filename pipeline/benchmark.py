"""Fixed-time vs AI on identical traffic.  benchmark.py run <scenario> <mode> <seed>  |  benchmark.py all  |  benchmark.py report"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.scenarios import *
import time, subprocess, glob
SEEDS = (201, 202, 203)      # 101-103 were used while tuning; these were not
OUT = DATA/"bench"; OUT.mkdir(exist_ok=True); WARM, T = 600, 1500; KINGS = (-0.0928, 51.4688)
def run(key, mode, seed):
    sc = SCEN[key]; S = load_static(); t0 = time.time(); model = load_model() if mode == "ai" else None
    s = Sim(mode, seed, sc["hour"], sc["level"], factors(key, S), WARM, model); rng = np.random.default_rng(seed)
    ed = near(S, *KINGS); shut = closure_edge(S, sc["closure"]) if "closure" in sc else None; far = [e for e in s.mon if e != shut and s.E[e]["len"] > 60 and s.router.path(e, ed, {k: d["len"] for k, d in s.E.items()})[1] and np.hypot(*np.subtract(s.E[e]["shape"][0], s.E[ed]["shape"][0])) > 1500]
    calls = list(rng.choice(far, 5, replace=False)); pend = incident_edges(S, seed, sc.get("incidents", 0)); inc = []; use = collections.Counter(); jam = collections.Counter()
    if "closure" in sc: s.close_road(closure_edge(S, sc["closure"]))
    for k in range(T + 500):
        if k < T:
            if k % 280 == 60 and calls: s.dispatch(calls.pop(), ed)
            if k >= 120 and pend and k % 5 == 0:
                for e in list(pend):
                    i = s.add_incident(e, 700, True)
                    if i: inc.append(i); pend.remove(e); break
        elif not s.ev: break
        s.step()
        if k < T and s.t % 10 == 0:
            for e in s.mon:
                n = L.edge.getLastStepVehicleNumber(e)
                if n: use[e] += n; jam[e] += s.speed[e] / s.E[e]["v"] < .35 and s.occ[e] > .15
        if k == T - 1: kp = s.kpi()
    ev = [dict(time=e["time"], stops=e["stops"], len=e["len"], ff=e["ff"], done=True) for e in s.ev_done] + [dict(time=s.t - e["t0"], stops=e["stops"], len=e["len"], ff=e["ff"], done=False) for e in s.ev.values()]
    json.dump(dict(key=key, mode=mode, seed=seed, kpi=kp, ev=ev, inc=[dict(edge=i["edge"], delay=i["found"] and i["found"] - i["t0"]) for i in inc], fp=getattr(s, "fp", 0), diverted=s.diverted,
                   use={e: v / 360 for e, v in use.items()}, jam=dict(jam)), open(OUT/f"{key}_{mode}_{seed}.json", "w"), default=float)
    print(key, mode, seed, f"{time.time()-t0:.0f}s tts {kp['tts']:.0f} jt {kp['jt']:.0f} arr {kp['arrived']} jam {kp['jam']} tp {kp['teleports']} ev {[e['time'] for e in ev]}", flush=True)
def report():
    R = {(d["key"], d["mode"], d["seed"]): d for d in (json.load(open(f)) for f in glob.glob(str(OUT/"*_*_*.json")))}; S = load_static(); rep = {}
    for key in SCEN:
        P = [(R[key, "fixed", s], R[key, "ai", s]) for s in SEEDS if (key, "fixed", s) in R and (key, "ai", s) in R]
        if not P: continue
        pct = lambda g: [100 * (g(b) - g(a)) / g(a) for a, b in P]; ex = lambda d: 3600 * d["kpi"]["tts"] / max(1, d["kpi"]["arrived"] + d["kpi"]["running"] + d["kpi"]["waiting"])
        evf, eva = [e["time"] for a, _ in P for e in a["ev"]], [e["time"] for _, b in P for e in b["ev"]]
        # did the jam just move? jammed road-minutes: roads that got better vs roads that got worse
        up = dn = 0
        for a, b in P:
            for e in set(a["jam"]) | set(b["jam"]): dj = (b["jam"].get(e, 0) - a["jam"].get(e, 0)) / 6; up += max(0, dj); dn += max(0, -dj)
        rep[key] = dict(name=SCEN[key]["name"], note=SCEN[key]["note"], runs=len(P), tts=[float(np.mean([a["kpi"]["tts"] for a, _ in P])), float(np.mean([b["kpi"]["tts"] for _, b in P]))], tts_pct=pct(lambda d: d["kpi"]["tts"]),
            mean_time=[float(np.mean([ex(a) for a, _ in P])), float(np.mean([ex(b) for _, b in P]))], arrived=[int(sum(a["kpi"]["arrived"] for a, _ in P)), int(sum(b["kpi"]["arrived"] for _, b in P))],
            jam_min=[sum(sum(a["jam"].values()) for a, _ in P) / 6 / len(P), sum(sum(b["jam"].values()) for _, b in P) / 6 / len(P)], jam_better=dn / len(P), jam_worse=up / len(P),
            ev=[float(np.mean(evf)), float(np.mean(eva))], ev_stops=[float(np.mean([e["stops"] for a, _ in P for e in a["ev"]])), float(np.mean([e["stops"] for _, b in P for e in b["ev"]]))], ev_n=len(eva),
            found=sum(i["delay"] is not None for _, b in P for i in b["inc"]), incidents=sum(len(b["inc"]) for _, b in P), teleports=[sum(a["kpi"]["teleports"] for a, _ in P), sum(b["kpi"]["teleports"] for _, b in P)])
        r = rep[key]; print(f"{key:11s} n{r['runs']} tts {np.mean(r['tts_pct']):+.1f}% {[round(x,1) for x in r['tts_pct']]} jam-min {r['jam_min'][0]:.0f}->{r['jam_min'][1]:.0f} (better {r['jam_better']:.0f}, worse {r['jam_worse']:.0f}) amb {r['ev'][0]:.0f}->{r['ev'][1]:.0f}s stops {r['ev_stops'][0]:.1f}->{r['ev_stops'][1]:.1f} arr {r['arrived']} tp {r['teleports']} inc {r['found']}/{r['incidents']}")
    json.dump(rep, open(DATA/"net/benchmark.json", "w"), indent=1)
if __name__ == "__main__":
    if sys.argv[1] == "run": run(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    elif sys.argv[1] == "report": report()
    else:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(int(sys.argv[2]) if len(sys.argv) > 2 else 2) as ex: list(ex.map(lambda a: subprocess.run([sys.executable, __file__, "run", *map(str, a)]), [(k, m, s) for s in SEEDS for k in SCEN for m in ("fixed", "ai") if not (OUT/f"{k}_{m}_{s}.json").exists()]))
        report()
