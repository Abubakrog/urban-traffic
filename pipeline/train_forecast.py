"""Train 5/10/15-minute congestion forecasts; score on whole runs never seen in training, against 'nothing changes'."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from env import *
import json, glob, pickle, numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
def export(m):
    """Trees as plain arrays, so simulations need not load scikit-learn."""
    T = [p[0].nodes for p in m._predictors]; off = np.cumsum([0] + [len(t) for t in T]); A = np.concatenate(T); o = np.repeat(off[:-1], [len(t) for t in T]); leaf = A["is_leaf"].astype(bool); me = np.arange(len(A))
    return dict(root=off[:-1], feat=np.where(leaf, 0, A["feature_idx"]).astype(np.int32), thr=np.where(leaf, np.inf, A["num_threshold"]), left=np.where(leaf, me, A["left"] + o).astype(np.int32),
                right=np.where(leaf, me, A["right"] + o).astype(np.int32), val=np.where(leaf, A["value"], 0), depth=int(A["depth"].max()), base=float(np.ravel(m._baseline_prediction)[0]))
R = {int(f.split("_")[-1][:-4]): np.load(f) for f in glob.glob(str(DATA/"train/run_*.npz"))}
test = [k for k in sorted(R) if k in (12, 14, 18)]; train = [k for k in R if k not in test]; J = .35; models, rep = {}, {}
flat = lambda a: a.reshape(-1, a.shape[-1]) if a.ndim == 3 else a.reshape(-1)
for h in (5, 10, 15):
    X, y = np.vstack([flat(R[k]["X"]) for k in train]), np.hstack([flat(R[k][f"y{h}"]) for k in train])
    Xt, yt = np.vstack([flat(R[k]["X"]) for k in test]), np.hstack([flat(R[k][f"y{h}"]) for k in test])
    m = HGB(max_iter=220, learning_rate=.07, max_leaf_nodes=40, l2_regularization=2, min_samples_leaf=80, loss="squared_error", random_state=0).fit(X, y)
    p, now = m.predict(Xt), Xt[:, 0]
    def auc(s, t): r = np.argsort(np.argsort(s)); n = t.sum(); return float((r[t].sum() - n * (n - 1) / 2) / (n * (~t).sum()))
    t = yt < J; new = t & (now > .6)
    rep[h] = dict(mae=float(np.abs(p - yt).mean()), mae_persist=float(np.abs(now - yt).mean()), rmse=float(((p-yt)**2).mean()**.5), rmse_persist=float(((now-yt)**2).mean()**.5),
                  auc=auc(-p, t), auc_persist=auc(-now, t), n=len(yt), jam_share=float(t.mean()), new_jam_auc=auc(-p[now > .6], t[now > .6]))
    from engine.sim import Trees
    assert np.allclose(Trees(export(m)).predict(Xt[:3000]), p[:3000], atol=1e-6)
    models[h] = m; print(h, {k: round(v, 3) for k, v in rep[h].items()})
det = [json.load(open(f)) for f in glob.glob(str(DATA/"train/det_*.json"))]; D = [d for r in det for d in r["det"]]; ok = [d["delay"] for d in D if d["delay"] is not None]
rep["detector"] = dict(total=len(D), found=len(ok), median_delay=float(np.median(ok)), false_alarms=sum(r["fp"] for r in det), hours=sum(r["hours"] for r in det))
print(rep["detector"]); pickle.dump({h: export(m) for h, m in models.items()}, open(ROOT/"models/forecast.pkl", "wb")); json.dump({**rep, "train_runs": train, "test_runs": test}, open(DATA/"net/forecast_report.json", "w"), indent=1)
