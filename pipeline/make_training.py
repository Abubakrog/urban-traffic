"""One simulated period with random hidden breakdowns -> forecast samples + incident-detector scorecard.  usage: make_training.py seed level mode hour"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.sim import *
import time
seed, level, mode, hour = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3], float(sys.argv[4])
rng = np.random.default_rng(seed); s = Sim(mode, seed, hour, level); X, Y, T, truth = [], [], [], []; t0 = time.time(); alerts_seen = {}
if mode != "ai": s._ctl = None
while s.t < 2700 and time.time() - t0 < 150:
    if s.t > 500 and s.t % 240 == 0 and s.t < 2300:
        i = s.add_incident(dur=int(rng.integers(300, 800)), full=bool(rng.random() < .4), rng=rng)
        if i: truth.append(i)
    s.step()
    if mode != "ai" and s.t % 5 == 0: s._detect()
    for e, a in s.alerts.items(): alerts_seen.setdefault((e, a["t"]), a)
    if s.t % SAMPLE == 0 and len(s.hist) > 3: X.append(s.features()); T.append(s.t); Y.append(s.hist[-1][:, 0])
n = len(X); H = {5: 10, 10: 20, 15: 30}; X, Y = np.array(X), np.array(Y); m = n - 30
np.savez_compressed(DATA/f"train/run_{seed}.npz", X=X[:m], **{f"y{h}": np.array([Y[i + k] for i in range(m)]) for h, k in H.items()})
det = [dict(delay=i["found"] - i["t0"] if i["found"] else None, full=i["full"], n=len(i["vehs"])) for i in truth]
fp = [k for k, a in alerts_seen.items() if a["true"] is None and not any(i["edge"] == k[0] for i in truth)]
json.dump(dict(det=det, fp=len(fp), hours=s.t / 3600), open(DATA/f"train/det_{seed}.json", "w"))
print(seed, level, mode, f"t={s.t} {time.time()-t0:.0f}s samples {m} incidents {len(det)} found {sum(d['delay'] is not None for d in det)} fp {len(fp)} delays {[d['delay'] for d in det]}")
