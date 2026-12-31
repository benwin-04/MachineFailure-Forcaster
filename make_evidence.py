"""Write the test log and acceptance-test evidence from real runs on this computer."""
import platform, subprocess, sys
from datetime import datetime
import numpy as np, pandas as pd, sklearn, streamlit
from core import *
from schedule import current_status, replay, summary


def header():
    return (f"Run on {datetime.now():%Y-%m-%d %H:%M} | {platform.system()} | Python {platform.python_version()} | "
            f"scikit-learn {sklearn.__version__} | pandas {pd.__version__} | streamlit {streamlit.__version__}\n\n")


def write(path, text):
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(header() + text)
    print(f"Wrote {path}")


def status_lines(B, trace, hours):
    out = []
    for s in current_status(B, build(trace), hours):
        out.append(f"  {s['machine']} at hour {s['hour']}: {s['state']} (risk {s['risk']:.1%})")
        out += [f"      limit stated: {w}" for w in s["limits"]]
    return out


def acceptance():
    B = load_model()
    raw = read_trace(DATA)[0]
    test = raw[raw.machine_id.isin(B["split"]["test"])]
    m = B["split"]["test"][0]
    f = build(test[test.machine_id == m])
    reset = f[f.cycle == 1].index[0]
    cols = ["operating_hours", "cycle", "maintenance_event", "vibration", "age", "vib_24", "vib_delta"]
    lines = [f"AT-01  Maintenance resets vibration readings ({m}, first reset)",
             f.loc[reset - 4:reset + 3, cols].round(3).to_string(index=False),
             "  Result: age returns to 0 and the averages restart from the first reading after the reset.", "",
             "AT-02  A new machine has no failure history"]
    new = read_trace("data/examples/new_machine.csv")[0]
    lines += status_lines(B, new, C["tech_hours"])
    lines += ["", "  Same machine with both sensors silent for its last 8 readings:"]
    silent = new.copy()
    silent.loc[silent.index[-8:], ["vibration", "temperature"]] = np.nan
    lines += status_lines(B, silent, C["tech_hours"])

    d = label(build(test))
    p, thr = risk(B, "classifier", d), B["thr"]["classifier"]
    table = pd.DataFrame([summary(d, replay(d, p, thr, h), h) for h in (6, 4, 2, 0)])
    lines += ["", "AT-03  Technician capacity is reduced (held-out machines, full replay)", table.to_string(index=False),
              f"  cost = {C['cost_missed']} x missed faults + {C['cost_inspection']} x inspections with no fault within {H} h",
              "", "  One day at hour 439, 6 h then 2 h:"]
    moment = test[test.operating_hours <= 439]
    for h in (6, 2):
        lines += [f"  -- {h} technician hours"] + [x for x in status_lines(B, moment, h) if "limit" not in x]

    machines, can = ["A", "B", "C"], {"A": True, "B": True, "C": True}
    lines += ["", "NFR-03  Human override (one inspection slot, risks A=0.9, B=0.5, C=0.01, alert level 0.1)",
              f"  model plan       : {plan(machines, [.9, .5, .01], .1, 1, can)}",
              f"  after skipping A : {plan(machines, [.9, .5, .01], .1, 1, can, {'A': 'Do not inspect'})}"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    run = subprocess.run([sys.executable, "-m", "pytest", "-v", "-p", "no:cacheprovider", "test_project.py"],
                         capture_output=True, text=True)
    write("reports/test_log.txt", run.stdout + run.stderr)
    write("reports/acceptance_evidence.txt", acceptance())
    sys.exit(run.returncode)
