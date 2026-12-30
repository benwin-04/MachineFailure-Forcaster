import numpy as np, pandas as pd, yaml
C = yaml.safe_load(open("config.yaml")); H = C["horizon"]
FEATURES = ["age","load","load_24","missing_6"] + [f"{p}_{s}" for p in ("vib","temp") for s in ("6","24","std","delta")]

def build(raw):
    """Past-only features, restarted at every maintenance or fault."""
    d = raw.sort_values(["machine_id","operating_hours"]).reset_index(drop=True)
    d["cycle"] = d.maintenance_event.ne("none").groupby(d.machine_id).transform(lambda s: s.shift(fill_value=False).cumsum())
    out = []
    for _, g in d.groupby(["machine_id","cycle"], sort=False):
        g = g.copy(); n = np.arange(len(g))
        g["age"] = g.operating_hours - g.operating_hours.iloc[0]
        for col, p in (("vibration","vib"), ("temperature","temp")):
            s = g[col]
            g[p+"_6"] = s.rolling(6, min_periods=1).mean()
            g[p+"_24"] = s.rolling(24, min_periods=1).mean()
            g[p+"_std"] = s.rolling(24, min_periods=2).std()
            g[p+"_delta"] = g[p+"_6"] - s.expanding(1).mean().where(n < 24).ffill()
        g["missing_6"] = g[["vibration","temperature"]].isna().mean(axis=1).rolling(6, min_periods=1).mean()
        g["load_24"] = g.load.rolling(24, min_periods=1).mean()
        out.append(g)
    return pd.concat(out)

def label(d):
    """1 = fault within H, 0 = no fault, NaN = censored. Fault rows are dropped."""
    g = d.groupby(["machine_id","cycle"])
    to_end = g.operating_hours.transform("max") - d.operating_hours
    failed = g.fault_date.transform("count") > 0
    y = np.where(failed, (to_end <= H).astype(float), np.where(to_end >= H, 0.0, np.nan))
    return d.assign(y=y, to_end=to_end, failed=failed)[d.fault_date.isna()]

def raw_score(b, name, X):
    if name == "usage_age": return b["km"][np.minimum(X.age.to_numpy().astype(int), len(b["km"])-1)]
    if name == "classifier": return b["clf"].decision_function(X[FEATURES])
    return -b["iso"].score_samples(X[FEATURES].fillna(b["median"]))

def risk(b, name, X):
    return b["cal"][name].predict_proba(raw_score(b, name, X).reshape(-1,1))[:,1]

def open_alerts(d, p, thr):
    """One alert per machine per H hours."""
    out, last = np.zeros(len(d), bool), {}
    for i, (m, h, v) in enumerate(zip(d.machine_id, d.operating_hours, p)):
        if v >= thr and h - last.get(m, -1e9) >= H: out[i], last[m] = True, h
    return out

def evaluate(d, p, thr):
    a = d.assign(alert=open_alerts(d, p, thr))
    faults = a[a.failed][["machine_id","cycle"]].drop_duplicates()
    hits = a[a.alert & (a.y == 1)].groupby(["machine_id","cycle"]).to_end.max()
    return len(faults), hits, int((a.alert & (a.y == 0)).sum())

def factors(b, row):
    base, drop = risk(b, "classifier", row)[0], {}
    for f in FEATURES:
        r = row.copy(); r[f] = b["median"][f]
        drop[f] = base - risk(b, "classifier", r)[0]
    return [f for f in sorted(drop, key=drop.get, reverse=True)[:3] if drop[f] > 0]

def limits(b, hist):
    last, w = hist.iloc[-1], []
    if hist.fault_date.notna().sum() == 0: w.append("No failure history for this machine")
    if last.age < 24: w.append("Warming up after maintenance")
    if pd.isna(last.vibration) or pd.isna(last.temperature): w.append("Sensor gap in latest reading")
    if any(last[f] < b["lo"][f] or last[f] > b["hi"][f] for f in FEATURES if f != "age"): w.append("Reading outside training range")
    return w
