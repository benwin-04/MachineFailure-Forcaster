"""Repeat the whole experiment on ten simulated datasets, to see how much one split can be trusted."""
import pandas as pd
from core import *
from simulate import simulate
from train import fit

SEEDS = (42, 1, 2, 3, 4, 5, 6, 7, 8, 9)


def main():
    rows = []
    for seed in SEEDS:
        cfg = {**C, "seed": seed}
        results = fit(validate(simulate(cfg))[0], cfg)[1]
        for r in results.itertuples():
            caught, faults = map(int, r.detected.split("/"))
            rows.append(dict(seed=seed, method=r.method, caught=caught, faults=faults,
                             false_alarms_per_day=r.false_alarms_per_day, test_cost=r.test_cost))
        print(f"seed {seed} done")
    per_seed = pd.DataFrame(rows)
    per_seed.to_csv("reports/robustness_by_seed.csv", index=False)
    g = per_seed.assign(recall=per_seed.caught / per_seed.faults).groupby("method", sort=False)
    out = g.agg(caught=("caught", "sum"), faults=("faults", "sum"), lowest_recall=("recall", "min"),
                highest_recall=("recall", "max"), false_alarms_per_day=("false_alarms_per_day", "mean"),
                test_cost=("test_cost", "sum")).reset_index()
    out.insert(3, "recall", out.caught / out.faults)
    out.round(3).to_csv("reports/robustness.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
