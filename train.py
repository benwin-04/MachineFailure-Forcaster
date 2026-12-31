"""Train on some machines, calibrate and set alert levels on others, evaluate on held-out machines."""
from datetime import datetime
import joblib, numpy as np, pandas as pd, sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from core import *

METHODS = ("usage_age", "vib_rule", "classifier", "isolation_forest")


def split_machines(ids, cfg):
    """Whole machines per part, in the proportions given by cfg['split']."""
    ids = [str(i) for i in np.random.default_rng(cfg["seed"]).permutation(sorted(ids))]
    n, total = len(ids), sum(cfg["split"])
    if n < 3:
        raise SystemExit("Need at least 3 machines: one each for training, validation and test.")
    n_train = min(max(1, round(n * cfg["split"][0] / total)), n - 2)
    n_val = min(max(1, round(n * cfg["split"][1] / total)), n - n_train - 1)
    return {"train": ids[:n_train], "val": ids[n_train:n_train + n_val], "test": ids[n_train + n_val:]}


def usage_age_curve(cycles):
    """Kaplan-Meier: chance of a fault within H, given hours since maintenance."""
    dur = cycles.dur.to_numpy().astype(int)
    n = dur.max() + H + 1
    at_risk = np.array([(dur >= x).sum() for x in range(n)])
    S = np.cumprod(1 - np.bincount(dur[cycles.ev > 0], minlength=n) / np.maximum(at_risk, 1))
    return 1 - S[np.minimum(np.arange(n) + H, n - 1)] / np.maximum(S, 1e-9)


def best_threshold(va, pv, cfg, cost_missed=None):
    """Alert level with the lowest validation cost."""
    cost_missed = cost_missed or cfg["cost_missed"]

    def cost(t):
        nf, hits, false = evaluate(va, pv, t)
        return cost_missed * (nf - len(hits)) + cfg["cost_inspection"] * false

    thr = min(np.unique(np.quantile(pv, np.linspace(.8, .999, 40))), key=cost)
    return float(thr), cost(thr)


def outlook_bands(va, p, thr, seed):
    """For ranges of risk score: how often a fault followed in validation, and how soon.

    The 95% range resamples whole maintenance cycles, because hourly rows are not independent."""
    known = va.assign(p=p).dropna(subset=["y"])
    cycle = known.machine_id + "/" + known.cycle.astype(str)
    rng, bands, low = np.random.default_rng(seed), [], 0.0
    for up in [thr] + [e for e in (.35, .65) if e > thr] + [1.01]:
        inside = (known.p >= low) & (known.p < up)
        per = pd.DataFrame({"c": cycle, "n": inside.astype(int), "k": (inside & (known.y == 1)).astype(int)})
        per = per.groupby("c")[["n", "k"]].sum().to_numpy()
        total = per[rng.integers(0, len(per), (1000, len(per)))].sum(axis=1)
        rates = total[total[:, 0] > 0, 1] / total[total[:, 0] > 0, 0]
        n, k = per.sum(axis=0)
        lead = known[inside & (known.y == 1)].to_end
        bands.append(dict(lower=low, upper=float(up), rows=int(n), cycles=int((per[:, 0] > 0).sum()),
                          rate=float(k / n) if n else None,
                          range=[float(q) for q in np.quantile(rates, [.025, .975])] if len(rates) else None,
                          lead=[float(q) for q in lead.quantile([.25, .5, .75])] if len(lead) else None))
        low = float(up)
    return bands


def fit(raw, cfg=C):
    """Returns (model bundle, results table, data by part)."""
    full = build(raw)
    d = label(full)
    split = split_machines(d.machine_id.unique(), cfg)
    tr, va, te = (d[d.machine_id.isin(split[k])] for k in ("train", "val", "test"))
    for name, part in (("training", tr), ("validation", va), ("test", te)):
        if not (part.y == 1).any():
            raise SystemExit(f"No faults in the {name} machines: use more machines or more hours.")
    known = tr.dropna(subset=["y"])
    cycles = full[full.machine_id.isin(split["train"])].groupby(["machine_id", "cycle"]).agg(
        dur=("age", "max"), ev=("fault_date", "count"))

    B = dict(version="v2", trained_at=datetime.now().isoformat(timespec="seconds"), sklearn=sklearn.__version__,
             config={k: cfg[k] for k in RETRAIN_KEYS}, split=split, km=usage_age_curve(cycles),
             median=known[FEATURES].median(), lo=known[FEATURES].quantile(.001), hi=known[FEATURES].quantile(.999),
             cal={}, thr={}, lead={})
    B["clf"] = HistGradientBoostingClassifier(class_weight="balanced", max_iter=150, learning_rate=.05,
                                              max_leaf_nodes=15, random_state=cfg["seed"]).fit(known[FEATURES], known.y)
    B["iso"] = IsolationForest(random_state=cfg["seed"]).fit(
        known[(known.y == 0) & (known.age >= 24)][FEATURES].fillna(B["median"]))

    results, vk, tk = [], va.y.notna(), te.y.notna()
    days = te.timestamp.str[:10].nunique()
    for name in METHODS:
        B["cal"][name] = LogisticRegression(alpha=1e-6, max_iter=1000).fit(
            raw_score(B, name, va[vk]).reshape(-1, 1), va.y[vk])
        pv, pt = risk(B, name, va), risk(B, name, te)
        thr, val_cost = best_threshold(va, pv, cfg)
        B["thr"][name] = thr
        nf, hits, false = evaluate(te, pt, thr)
        val_hits = evaluate(va, pv, thr)[1]
        B["lead"][name] = float(val_hits.median()) if len(val_hits) else 0.0
        # second lead measure: first hour inside the window with risk above the level (ignores the one-alert limit)
        above = te.assign(p=pt)
        above = above[(above.y == 1) & (above.p >= thr)].groupby(["machine_id", "cycle"]).to_end.max()
        k, q = len(hits) / nf, 1.96**2 / nf
        mid, half = (k + q/2) / (1 + q), 1.96 * np.sqrt(k*(1-k)/nf + q/(4*nf)) / (1 + q)   # Wilson interval
        results.append(dict(
            method=name, threshold=round(thr, 3), detected=f"{len(hits)}/{nf}", recall=round(k, 2),
            recall_95ci=f"{max(mid-half, 0):.2f}-{min(mid+half, 1):.2f}",
            median_lead_h=hits.median() if len(hits) else 0, warned_8h_or_more=int((hits >= 8).sum()),
            median_above_level_h=above.median() if len(above) else 0, above_level_8h_or_more=int((above >= 8).sum()),
            false_alarms=false, false_alarms_per_day=round(false / days, 3),
            false_alarms_per_machine_day=round(false / days / len(split["test"]), 3),
            pr_auc=round(average_precision_score(te.y[tk], pt[tk]), 3),
            brier=round(brier_score_loss(te.y[tk], pt[tk]), 4), validation_cost=int(val_cost),
            test_cost=int(cfg["cost_missed"] * (nf - len(hits)) + cfg["cost_inspection"] * false)))
    B["bands"] = outlook_bands(va, risk(B, "classifier", va), B["thr"]["classifier"], cfg["seed"])
    # the vibration rule's alert level in vibration units, for display
    cal = B["cal"]["vib_rule"]
    t = B["thr"]["vib_rule"]
    B["rule_level"] = float((np.log(t / (1 - t)) - cal.intercept_[0]) / cal.coef_[0, 0])
    return B, pd.DataFrame(results), dict(full=full, train=tr, val=va, test=te)


def false_alarm_types(a):
    false = a[a.alert & (a.y == 0)]
    kind = np.select([~false.failed, false.to_end <= 3 * H],
                     ["cycle ended with no fault", f"early warning: fault {H + 1} to {3 * H} h later"],
                     f"fault more than {3 * H} h later")
    return false.assign(kind=kind)


def error_analysis(B, te):
    """Three examples of different error types, and error rates by data subset."""
    p, thr = risk(B, "classifier", te), B["thr"]["classifier"]
    a = te.assign(p=p, flag=p >= thr, alert=open_alerts(te, p, thr))
    false = false_alarm_types(a)
    examples = []
    hits = a[a.alert & (a.y == 1)].groupby(["machine_id", "cycle"]).to_end.max()
    if len(hits):   # an alert just before the window blocks the next one for H hours
        m, c = hits.idxmin()
        early = false[(false.machine_id == m) & (false.cycle == c)].sort_values("to_end").head(1)
        if len(early):
            examples.append(early.assign(error=f"false alarm {int(early.to_end.iloc[0]) - H} h before the window; "
                                               f"next alert only {int(hits.min())} h before the fault"))
    wanted = ["cycle ended with no fault", f"fault more than {3 * H} h later", f"early warning: fault {H + 1} to {3 * H} h later"]
    for kind in wanted:
        group = false[false.kind == kind].sort_values("p", ascending=False)
        if len(group):
            used = {x for e in examples for x in e.machine_id}
            pick = group[~group.machine_id.isin(used)]
            examples.append((pick if len(pick) else group).head(1).assign(error=f"false alarm, {kind}"))
    ex = pd.concat(examples).head(3)
    ex = ex.assign(hours_to_fault=np.where(ex.failed, ex.to_end, np.nan), risk=ex.p.round(2))
    ex = ex[["error", "machine_id", "timestamp", "risk", "age", "vib_delta", "temp_delta", "hours_to_fault"]].round(2)

    groups = {
        "machine": a.machine_id,
        "hours since maintenance": pd.cut(a.age, [-1, 167, 335, 10**9], labels=["0-167", "168-335", "336+"]).astype(str),
        "sensor gaps in last 6 h": np.where(a.missing_6 > 0, "some", "none"),
        "average load, last 24 h": np.where(a.load_24 >= .55, "0.55 or more", "below 0.55"),
    }
    rows = []
    for subset, key in groups.items():
        for value, g in a.groupby(np.asarray(key)):
            rows.append(dict(subset=subset, value=value, rows=int(g.y.notna().sum()), positive_rows=int((g.y == 1).sum()),
                             row_recall=round(g[g.y == 1].flag.mean(), 2) if (g.y == 1).any() else None,
                             row_false_positive_rate=round(g[g.y == 0].flag.mean(), 3) if (g.y == 0).any() else None,
                             false_alarms=int((g.alert & (g.y == 0)).sum())))
    types = false.kind.value_counts().rename_axis("false_alarm_type").reset_index(name="count")
    return ex, pd.DataFrame(rows), types


def label_timeline(full, split):
    """One row per maintenance cycle: how it ended and which hours are positive or unknown."""
    part = {m: k for k, ids in split.items() for m in ids}
    rows = []
    for (m, c), g in full.groupby(["machine_id", "cycle"]):
        failed = g.fault_date.notna().any()
        first, last = int(g.operating_hours.iloc[0]), int(g.operating_hours.iloc[-1])
        ended = "fault" if failed else "preventive maintenance" if g.maintenance_event.iloc[-1] == "preventive" else "end of data"
        rows.append(dict(machine_id=m, cycle=int(c), part=part[m], first_hour=first, last_hour=last, ended_by=ended,
                         censored=int(not failed), positive_from_hour=max(first, last - H) if failed else None,
                         unknown_from_hour=None if failed else max(first, last - H + 1)))
    out = pd.DataFrame(rows)
    return out.astype({"positive_from_hour": "Int64", "unknown_from_hour": "Int64"})


def main():
    try:
        raw, notes = read_trace(DATA)
    except TraceError as e:
        raise SystemExit(f"Error: {e}")
    B, results, parts = fit(raw)
    joblib.dump(B, MODEL, compress=3)
    results.to_csv("reports/results.csv", index=False)
    examples, subsets, types = error_analysis(B, parts["test"])
    examples.to_csv("reports/errors.csv", index=False)
    subsets.to_csv("reports/error_by_subset.csv", index=False)
    types.to_csv("reports/false_alarm_types.csv", index=False)
    label_timeline(parts["full"], B["split"]).to_csv("reports/label_timeline.csv", index=False)
    print(results.to_string(index=False))
    print(f"Saved {MODEL}; vibration rule alerts at a rise of {B['rule_level']:.2f}")


if __name__ == "__main__":
    main()
