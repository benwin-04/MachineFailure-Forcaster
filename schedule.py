"""Replay end-of-day inspection scheduling within technician hours."""
import argparse, os, sys
import pandas as pd
from core import *


def capacity(hours):
    return int(hours // C["hours_per_inspection"])


def day_ends(d, p):
    """Last reading of each machine on each day, with its risk."""
    return d.assign(p=p, day=d.timestamp.str[:10]).groupby(["day", "machine_id"]).tail(1)


def replay(d, p, thr, hours):
    """End-of-day inspections, highest risk first."""
    cap = capacity(hours)
    last, picks = {}, []
    for day, g in day_ends(d, p).groupby("day"):
        n = 0
        for r in g.sort_values("p", ascending=False).itertuples():
            if n == cap or r.p < thr:
                break
            if r.operating_hours - last.get(r.machine_id, -1e9) < H:
                continue
            last[r.machine_id] = r.operating_hours
            n += 1
            picks.append(dict(day=day, machine=r.machine_id, cycle=r.cycle, risk=r.p, y=r.y))
    return pd.DataFrame(picks, columns="day machine cycle risk y".split())


def summary(d, picks, hours):
    total = len(d[d.failed][["machine_id", "cycle"]].drop_duplicates())
    caught = len(picks[picks.y == 1][["machine", "cycle"]].drop_duplicates())
    wasted = int((picks.y == 0).sum())
    return dict(tech_hours=hours, inspections=len(picks), faults_caught=caught, faults_missed=total - caught,
                wasted=wasted, cost=C["cost_missed"] * (total - caught) + C["cost_inspection"] * wasted)


def current_status(B, full, hours):
    """What to do now, at the last reading of each machine in the trace."""
    latest = full.groupby("machine_id").tail(1)
    p = risk(B, "classifier", latest)
    hist = {m: full[full.machine_id == m] for m in latest.machine_id}
    state = plan(list(latest.machine_id), p, B["thr"]["classifier"], capacity(hours),
                 {m: assessable(h) for m, h in hist.items()})
    return [dict(machine=r.machine_id, hour=r.operating_hours, risk=v, state=state[r.machine_id],
                 outlook=outlook(B, v), limits=limits(B, hist[r.machine_id]))
            for r, v in zip(latest.itertuples(), p)]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trace", help="CSV trace to replay (default: the held-out test machines)")
    ap.add_argument("--hours", type=float, default=C["tech_hours"], help="technician hours per day")
    ap.add_argument("--out", help="folder for the result files")
    a = ap.parse_args()
    if a.hours < 0:
        sys.exit("Error: --hours cannot be negative.")
    custom = bool(a.trace) and not (os.path.exists(a.trace) and os.path.samefile(a.trace, DATA))
    try:
        B = load_model()
        raw, notes = read_trace(a.trace or DATA)
    except (TraceError, ModelError) as e:
        sys.exit(f"Error: {e}")
    if not custom:
        raw = raw[raw.machine_id.isin(B["split"]["test"])]
    full = build(raw)
    d = label(full)
    thr = B["thr"]["classifier"]
    p = risk(B, "classifier", d)
    for note in notes:
        print(f"Note: {note}")

    print(f"Now, with {a.hours:g} technician hours (end of trace):")
    for s in current_status(B, full, a.hours):
        score = f"risk {s['risk']:.0%}" if s["state"] != "Cannot assess" else "risk not assessable"
        print(f"  {s['machine']} at hour {s['hour']}: {s['state']}, {score}")
        band = s["outlook"]
        if s["state"] in ("Inspect today", "Waiting for technician") and band["lead"]:
            print(f"      similar validation readings: fault within {H} h {band['rate']:.0%} of the time, "
                  f"usually {band['lead'][0]:.0f}-{band['lead'][2]:.0f} h ahead")
        for w in s["limits"]:
            print(f"      limit: {w}")

    levels = sorted({a.hours, float(C["tech_hours"]), 4.0, float(C["hours_per_inspection"])}, reverse=True)
    wanted = day_ends(d, p).query("p >= @thr").groupby("day").size()
    table = pd.DataFrame([dict(summary(d, replay(d, p, thr, h), h), days_over_capacity=int((wanted > capacity(h)).sum()))
                          for h in levels])
    if not d.failed.any():
        print("\nNo faults recorded in this trace, so caught and missed faults cannot be judged.")
        table = table.drop(columns=["faults_caught", "faults_missed", "cost"])
    print(f"\nReplay of the whole trace ({d.machine_id.nunique()} machine(s)):")
    print(table.to_string(index=False))

    folder = a.out or ("reports/replay" if custom else "reports")
    prefix = os.path.splitext(os.path.basename(a.trace))[0] + "_" if custom else ""
    os.makedirs(folder, exist_ok=True)
    table.to_csv(f"{folder}/{prefix}schedule.csv", index=False)
    replay(d, p, thr, a.hours).to_csv(f"{folder}/{prefix}inspections.csv", index=False)
    print(f"\nSaved {folder}/{prefix}schedule.csv and {prefix}inspections.csv")


if __name__ == "__main__":
    main()
