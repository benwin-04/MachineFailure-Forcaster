"""Shared logic: input checks, features, labels, scoring, alert evaluation and applicability limits."""
import joblib, numpy as np, pandas as pd, yaml

with open("config.yaml", encoding="utf-8") as fh:
    C = yaml.safe_load(fh)
H = C["horizon"]
DATA = "data/raw/sensor_log.csv"
MODEL = "models/model_v2.joblib"
FEATURES = ["age", "load", "load_24", "missing_6"] + [f"{p}_{s}" for p in ("vib", "temp") for s in ("6", "24", "std", "delta")]
REQUIRED = ["machine_id", "timestamp", "operating_hours", "temperature", "vibration", "load", "maintenance_event"]
EVENTS = {"none", "preventive", "corrective"}
RETRAIN_KEYS = ("seed", "horizon", "machines", "hours_per_machine", "split")


class TraceError(ValueError):
    """A machine trace that cannot be used, with a message the user can act on."""


class ModelError(RuntimeError):
    """The saved model is missing or does not match config.yaml."""


def load_model(path=MODEL):
    try:
        b = joblib.load(path)
    except FileNotFoundError:
        raise ModelError(f"No saved model at {path}. Run: python train.py") from None
    changed = [k for k in RETRAIN_KEYS if b["config"].get(k) != C.get(k)]
    if changed:
        raise ModelError(f"config.yaml changed ({', '.join(changed)}) after the model was trained. "
                         "Run: python simulate.py && python train.py")
    return b


def validate(raw):
    """Check a trace against the schema. Returns (clean copy, notes for the user)."""
    d, notes = raw.copy(), []
    missing = [c for c in REQUIRED if c not in d.columns]
    if missing:
        raise TraceError(f"Missing column(s): {', '.join(missing)}. Use the same columns as {DATA}.")
    if d.empty:
        raise TraceError("The trace has a header but no rows.")
    if "fault_date" not in d.columns:
        d["fault_date"] = np.nan
        notes.append("No fault_date column: treated as no recorded faults, so missed faults cannot be counted.")
    for c in ("operating_hours", "temperature", "vibration", "load"):
        values = pd.to_numeric(d[c], errors="coerce")
        bad = d[c][values.isna() & d[c].notna()]
        if len(bad):
            raise TraceError(f"Column {c} has a value that is not a number: {bad.iloc[0]!r}.")
        d[c] = values.astype(float)
        if c == "operating_hours" and values.notna().all() and (values % 1 == 0).all():
            d[c] = values.astype(int)
    if d.machine_id.isna().any() or d.operating_hours.isna().any():
        raise TraceError("machine_id and operating_hours must be filled on every row.")
    for c in ("operating_hours", "vibration", "load"):
        if (d[c] < 0).any():
            raise TraceError(f"Column {c} has negative values.")
    d["machine_id"] = d.machine_id.astype(str)
    if d.duplicated(["machine_id", "operating_hours"]).any():
        raise TraceError("Two rows share the same machine_id and operating_hours.")
    d["maintenance_event"] = d.maintenance_event.astype(object).where(d.maintenance_event.notna(), "none").astype(str).str.strip().str.lower()
    unknown = sorted(set(d.maintenance_event) - EVENTS)
    if unknown:
        raise TraceError(f"Unknown maintenance_event {unknown[0]!r}. Use none, preventive or corrective.")
    stamps = pd.to_datetime(d.timestamp, errors="coerce")
    if stamps.isna().any():
        raise TraceError("timestamp has values that are not dates.")
    d["timestamp"] = stamps.dt.strftime("%Y-%m-%d %H:%M:%S")
    if (d.load > 1).any():
        notes.append("load is above 1: check that it is a fraction from 0 to 1.")
    return d.sort_values(["machine_id", "operating_hours"]).reset_index(drop=True), notes


def read_trace(source):
    try:
        raw = pd.read_csv(source)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as e:
        raise TraceError(f"Not a readable CSV file ({e}).") from None
    except FileNotFoundError:
        raise TraceError(f"File not found: {source}") from None
    return validate(raw)


def build(raw):
    """Past-only features, restarted after every maintenance event or fault."""
    d = raw.sort_values(["machine_id", "operating_hours"]).reset_index(drop=True)
    ends = d.maintenance_event.ne("none") | d.fault_date.notna()   # a logged fault always closes the cycle
    d["cycle"] = ends.groupby(d.machine_id).transform(lambda s: s.shift(fill_value=False).cumsum())
    out = []
    for _, g in d.groupby(["machine_id", "cycle"], sort=False):
        g = g.copy()
        n = np.arange(len(g))
        g["age"] = g.operating_hours - g.operating_hours.iloc[0]
        for col, p in (("vibration", "vib"), ("temperature", "temp")):
            s = g[col].astype(float)
            g[p + "_6"] = s.rolling(6, min_periods=1).mean()
            g[p + "_24"] = s.rolling(24, min_periods=1).mean()
            g[p + "_std"] = s.rolling(24, min_periods=2).std()
            # baseline = mean of the first 24 readings of this cycle, then frozen
            g[p + "_delta"] = g[p + "_6"] - s.expanding(1).mean().where(n < 24).ffill()
        g["missing_6"] = g[["vibration", "temperature"]].isna().mean(axis=1).rolling(6, min_periods=1).mean()
        g["load_24"] = g.load.rolling(24, min_periods=1).mean()
        out.append(g)
    return pd.concat(out)


def label(d):
    """1 = fault within H, 0 = no fault, NaN = censored (unknown). Fault rows are dropped."""
    g = d.groupby(["machine_id", "cycle"])
    to_end = g.operating_hours.transform("max") - d.operating_hours
    failed = g.fault_date.transform("count") > 0
    y = np.where(failed, (to_end <= H).astype(float), np.where(to_end >= H, 0.0, np.nan))
    return d.assign(y=y, to_end=to_end, failed=failed)[d.fault_date.isna()]


def raw_score(b, name, X):
    if name == "usage_age":
        return b["km"][np.minimum(X.age.to_numpy().astype(int), len(b["km"]) - 1)]
    if name == "vib_rule":
        return X.vib_delta.fillna(0).to_numpy()
    if name == "classifier":
        return b["clf"].decision_function(X[FEATURES])
    return -b["iso"].score_samples(X[FEATURES].fillna(b["median"]))


def risk(b, name, X):
    return b["cal"][name].predict_proba(raw_score(b, name, X).reshape(-1, 1))[:, 1]


def open_alerts(d, p, thr):
    """One alert per machine per H hours."""
    out, last = np.zeros(len(d), bool), {}
    for i, (m, h, v) in enumerate(zip(d.machine_id, d.operating_hours, p)):
        if v >= thr and h - last.get(m, -1e9) >= H:
            out[i], last[m] = True, h
    return out


def evaluate(d, p, thr):
    """(number of faults, lead hours of each detected fault, number of false alarms)."""
    a = d.assign(alert=open_alerts(d, p, thr))
    faults = a[a.failed][["machine_id", "cycle"]].drop_duplicates()
    hits = a[a.alert & (a.y == 1)].groupby(["machine_id", "cycle"]).to_end.max()
    return len(faults), hits, int((a.alert & (a.y == 0)).sum())


def factors(b, row):
    """Up to three readings that raise the estimate most, by resetting each to its typical value."""
    base, drop = risk(b, "classifier", row)[0], {}
    for f in FEATURES:
        r = row.copy()
        r[f] = b["median"][f]
        drop[f] = base - risk(b, "classifier", r)[0]
    return [f for f in sorted(drop, key=drop.get, reverse=True)[:3] if drop[f] > 0]


def outlook(b, p):
    """What happened in validation to readings with a similar risk score."""
    return next((band for band in b["bands"] if p < band["upper"]), b["bands"][-1])


def assessable(hist):
    """False when there is no vibration or temperature reading in the last 6 rows."""
    return bool(hist[["vibration", "temperature"]].tail(6).notna().any().any())


def limits(b, hist):
    """Plain-language reasons to trust the estimate less, for one machine's history."""
    last, w = hist.iloc[-1], []
    machine = str(last.machine_id)
    if not any(machine in map(str, ids) for ids in b["split"].values()):
        w.append("Machine was not part of the data used to build the model")
    if hist.fault_date.notna().sum() == 0:
        w.append("No failure history for this machine")
    if not assessable(hist):
        w.append("No sensor readings in the last 6 readings: risk cannot be assessed")
    elif pd.isna(last.vibration) or pd.isna(last.temperature):
        w.append("Sensor gap in latest reading")
    if last.cycle == 0 and hist.operating_hours.iloc[0] > 0:
        w.append("No maintenance in this trace: rise is measured from the first reading and may understate wear")
    if last.age < 24:
        w.append("Warming up: fewer than 24 hours of readings since the last reset")
    if not np.allclose(hist.operating_hours.tail(24).diff().dropna(), 1):
        w.append("Readings are not hourly: averaging windows cover a different time span")
    if any(last[f] < b["lo"][f] or last[f] > b["hi"][f] for f in FEATURES if f != "age"):
        w.append("Reading outside the training range")
    return w


def plan(machines, p, thr, slots, can_assess, decisions=None):
    """Today's inspection list: model recommendation, adjusted by human decisions.

    decisions maps machine -> 'Inspect' or 'Do not inspect'. Returns {machine: state}."""
    decisions = decisions or {}
    score = dict(zip(machines, p))
    wanted = [m for m in machines if decisions.get(m) == "Inspect"]                      # human requests first
    wanted += sorted((m for m in machines if m not in decisions and can_assess[m] and score[m] >= thr),
                     key=score.get, reverse=True)
    state = {m: ("No alert" if can_assess[m] else "Cannot assess") for m in machines}
    state.update({m: "Skipped by reviewer" for m in machines if decisions.get(m) == "Do not inspect"})
    state.update({m: ("Inspect today" if i < slots else "Waiting for technician") for i, m in enumerate(wanted)})
    return state
