import argparse, joblib, pandas as pd
from core import *

def replay(d, p, thr, hours):
    """End-of-day inspections, highest risk first."""
    cap = int(hours // C["hours_per_inspection"])
    ends = d.assign(p=p, day=d.timestamp.str[:10]).groupby(["day","machine_id"]).tail(1)
    last, picks = {}, []
    for day, g in ends.groupby("day"):
        n = 0
        for r in g.sort_values("p", ascending=False).itertuples():
            if n == cap or r.p < thr: break
            if r.operating_hours - last.get(r.machine_id, -1e9) < H: continue
            last[r.machine_id] = r.operating_hours; n += 1
            picks.append(dict(day=day, machine=r.machine_id, cycle=r.cycle, risk=r.p, y=r.y))
    return pd.DataFrame(picks, columns="day machine cycle risk y".split())

def summary(d, picks, hours):
    total = len(d[d.failed][["machine_id","cycle"]].drop_duplicates())
    caught = len(picks[picks.y == 1][["machine","cycle"]].drop_duplicates())
    return dict(tech_hours=hours, inspections=len(picks), faults_caught=caught, faults_missed=total-caught, wasted=int((picks.y == 0).sum()))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--trace", default="data/raw/sensor_log.csv"); ap.add_argument("--hours", type=float, default=C["tech_hours"])
    a = ap.parse_args(); B = joblib.load("models/model_v1.joblib")
    d = label(build(pd.read_csv(a.trace)))
    if a.trace.endswith("sensor_log.csv"): d = d[d.machine_id.isin(B["split"]["test"])]
    p = risk(B, "classifier", d)
    levels = sorted({a.hours, C["tech_hours"], C["hours_per_inspection"]}, reverse=True)
    t = pd.DataFrame([summary(d, replay(d, p, B["thr"]["classifier"], h), h) for h in levels])
    t.to_csv("reports/schedule.csv", index=False); print(t.to_string(index=False))
    replay(d, p, B["thr"]["classifier"], a.hours).to_csv("reports/inspections.csv", index=False)
