"""Compare alert policies, and see how the alert level moves with the cost of a missed fault."""
import numpy as np, pandas as pd
from core import *
from schedule import capacity, day_ends, replay, summary
from train import best_threshold


def fixed_interval(d, hours):
    """No model: inspect each machine every H operating hours, longest-waiting first."""
    last, picks = {}, []
    for day, g in day_ends(d, np.ones(len(d))).groupby("day"):
        due = [r for r in g.itertuples() if r.operating_hours - last.get(r.machine_id, -1e9) >= H]
        for r in sorted(due, key=lambda r: last.get(r.machine_id, -1e9))[:capacity(hours)]:
            last[r.machine_id] = r.operating_hours
            picks.append(dict(day=day, machine=r.machine_id, cycle=r.cycle, risk=1.0, y=r.y))
    return pd.DataFrame(picks, columns="day machine cycle risk y".split())


def main():
    B = load_model()
    raw, _ = read_trace(DATA)
    d = label(build(raw))
    va, te = (d[d.machine_id.isin(B["split"][k])] for k in ("val", "test"))
    names = {"classifier": "Classifier risk", "vib_rule": "Vibration-rise rule",
             "usage_age": "Usage age", "isolation_forest": "Isolation Forest"}
    rows = []
    for hours in sorted({C["tech_hours"], C["hours_per_inspection"]}, reverse=True):
        for key, title in names.items():
            picks = replay(te, risk(B, key, te), B["thr"][key], hours)
            rows.append(dict(policy=title, **summary(te, picks, hours)))
        rows.append(dict(policy=f"Fixed interval (every {H} h, no model)", **summary(te, fixed_interval(te, hours), hours)))
    policies = pd.DataFrame(rows)
    policies.to_csv("reports/policies.csv", index=False)
    print(policies.to_string(index=False))

    rows = []
    for ratio in (2, 5, 10, 20):
        for key in ("classifier", "vib_rule"):
            thr, _ = best_threshold(va, risk(B, key, va), C, cost_missed=ratio * C["cost_inspection"])
            nf, hits, false = evaluate(te, risk(B, key, te), thr)
            rows.append(dict(missed_to_wasted_cost=f"{ratio}:1", method=names[key], alert_level=round(thr, 3),
                             detected=f"{len(hits)}/{nf}", false_alarms=false))
    sens = pd.DataFrame(rows)
    sens.to_csv("reports/cost_sensitivity.csv", index=False)
    print()
    print(sens.to_string(index=False))


if __name__ == "__main__":
    main()
