import numpy as np, pandas as pd, joblib, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve
from core import *

raw = pd.read_csv("data/raw/sensor_log.csv"); full = build(raw); d = label(full)
rng = np.random.default_rng(C["seed"]); ids = rng.permutation(sorted(d.machine_id.unique()))
a, b_, _ = C["split"]; split = {"train": ids[:a], "val": ids[a:a+b_], "test": ids[a+b_:]}
tr, va, te = (d[d.machine_id.isin(split[k])] for k in split)
known = tr.dropna(subset=["y"])

# Kaplan-Meier usage-age baseline, training machines only
cyc = full[full.machine_id.isin(split["train"])].groupby(["machine_id","cycle"]).agg(dur=("age","max"), ev=("fault_date","count"))
dur = cyc.dur.to_numpy().astype(int); n = dur.max() + H + 1
at = np.array([(dur >= x).sum() for x in range(n)])
S = np.cumprod(1 - np.bincount(dur[cyc.ev > 0], minlength=n) / np.maximum(at, 1))
km = 1 - S[np.minimum(np.arange(n)+H, n-1)] / np.maximum(S, 1e-9)

B = dict(version="v1", km=km, split={k: list(v) for k, v in split.items()},
         median=known[FEATURES].median(), lo=known[FEATURES].quantile(.001), hi=known[FEATURES].quantile(.999), cal={}, thr={}, lead={})
B["clf"] = HistGradientBoostingClassifier(class_weight="balanced", max_iter=150, learning_rate=.05, max_leaf_nodes=15, random_state=C["seed"]).fit(known[FEATURES], known.y)
B["iso"] = IsolationForest(random_state=C["seed"]).fit(known[(known.y == 0) & (known.age >= 24)][FEATURES].fillna(B["median"]))

res, curves = [], {}; vk, tk = va.y.notna(), te.y.notna()
for name in ("usage_age", "classifier", "isolation_forest"):
    B["cal"][name] = LogisticRegression(C=1e6, max_iter=1000).fit(raw_score(B, name, va[vk]).reshape(-1,1), va.y[vk])
    pv, pt = risk(B, name, va), risk(B, name, te)
    def cost(t):
        nf, hits, false = evaluate(va, pv, t)
        return C["cost_missed"]*(nf-len(hits)) + C["cost_inspection"]*false
    B["thr"][name] = thr = min(np.unique(np.quantile(pv, np.linspace(.8, .999, 40))), key=cost)
    nf, hits, false = evaluate(te, pt, thr)
    B["lead"][name] = float(evaluate(va, pv, thr)[1].median())
    k = len(hits)/nf; q = 1.96**2/nf
    mid, half = (k+q/2)/(1+q), 1.96*np.sqrt(k*(1-k)/nf + q/(4*nf))/(1+q)   # Wilson interval
    res.append(dict(method=name, threshold=round(thr,3), detected=f"{len(hits)}/{nf}", recall=round(len(hits)/nf,2),
        recall_95ci=f"{mid-half:.2f}-{mid+half:.2f}", median_lead_h=hits.median(),
        false_alarms_per_day=round(false/te.timestamp.str[:10].nunique(),3),
        pr_auc=round(average_precision_score(te.y[tk], pt[tk]),3), brier=round(brier_score_loss(te.y[tk], pt[tk]),4)))
    curves[name] = precision_recall_curve(te.y[tk], pt[tk])[:2]
    if name == "classifier":
        al = te.assign(p=pt, alert=open_alerts(te, pt, thr))
        got = set(hits.index)
        miss = al[al.failed & (al.to_end <= H)].groupby(["machine_id","cycle"]).tail(1)
        miss = miss[[k not in got for k in zip(miss.machine_id, miss.cycle)]].head(2).assign(error="missed fault")
        fa = al[al.alert & (al.y == 0)].head(3).assign(error="false alarm")
        pd.concat([miss, fa]).head(3)[["error","machine_id","timestamp","p","age","vib_delta","temp_delta"]].to_csv("reports/errors.csv", index=False)
pd.DataFrame(res).to_csv("reports/results.csv", index=False); print(pd.DataFrame(res).to_string(index=False))
joblib.dump(B, "models/model_v1.joblib")

def save(name, title, x, y):
    plt.title(title); plt.xlabel(x); plt.ylabel(y); plt.tight_layout(); plt.savefig(f"reports/{name}.png", dpi=150); plt.close()
for k, (col, mk) in {"corrective": ("red","x"), "preventive": ("blue","|")}.items():
    e = raw[raw.maintenance_event == k]; plt.scatter(e.operating_hours, e.machine_id, c=col, marker=mk, label=k)
plt.legend(); save("timeline", "Fault and maintenance timeline", "operating hours", "machine")
raw[raw.machine_id == ids[0]].plot(x="operating_hours", y="vibration", figsize=(10,4)); save("vibration", f"Vibration with resets, {ids[0]}", "operating hours", "vibration")
for k, (p, r) in curves.items(): plt.plot(r, p, label=k)
plt.legend(); save("pr_curve", "Precision-recall on held-out machines", "recall", "precision")
