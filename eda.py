"""Data summary and the report figures. Run after train.py."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from matplotlib.patches import FancyBboxPatch, Patch
from matplotlib.lines import Line2D
from sklearn.metrics import precision_recall_curve
from core import *
from train import label_timeline

INK, TEAL, RED, SLATE, PALE, BLUE = "#102A43", "#0B6E75", "#C62F2F", "#52667A", "#D5DDE6", "#2F6690"
LINES = {"classifier": ("Classifier", "#2a78d6", "-"), "vib_rule": ("Vibration rule", "#eda100", "-"),
         "usage_age": ("Usage age", "#008300", "--"), "isolation_forest": ("Isolation Forest", "#1baf7a", ":")}
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#8795A5", "axes.labelcolor": INK, "text.color": INK,
                     "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    fig.savefig(f"reports/{name}.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def summary_table(raw):
    rows = []
    for c in ("temperature", "vibration", "load"):
        s = raw[c]
        q1, q3 = s.quantile([.25, .75])
        out = ((s < q1 - 1.5*(q3 - q1)) | (s > q3 + 1.5*(q3 - q1))).sum()
        rows.append(dict(field=c, missing=int(s.isna().sum()), missing_pct=round(100*s.isna().mean(), 2),
                         mean=round(s.mean(), 3), std=round(s.std(), 3), min=s.min(), median=s.median(),
                         max=s.max(), outliers_1_5_iqr=int(out)))
    pd.DataFrame(rows).to_csv("reports/eda_summary.csv", index=False)


def timeline(full, split):
    t = label_timeline(full, split)
    machines = sorted(split["test"])
    zoom = machines[-1]
    z = t[t.machine_id == zoom]
    end_pm = z[z.ended_by == "preventive maintenance"].last_hour
    lo, hi = (int(end_pm.iloc[0]) - 150, int(end_pm.iloc[0]) + 20) if len(end_pm) else (0, 700)
    fig, (a, b) = plt.subplots(2, 1, figsize=(10, 6), gridspec_kw={"height_ratios": [2.2, 1]})

    def draw(ax, names, markers=True):
        for y, m in enumerate(names):
            for r in t[t.machine_id == m].itertuples():
                ax.barh(y, r.last_hour - r.first_hour + 1, left=r.first_hour, height=.5, color=PALE)
                if r.censored:
                    ax.barh(y, r.last_hour - r.unknown_from_hour + 1, left=r.unknown_from_hour, height=.5,
                            color="white", edgecolor=SLATE, hatch="////", linewidth=.6)
                    if r.ended_by == "preventive maintenance":
                        ax.plot(r.last_hour + .5, y, marker="|", ms=17, mew=2.2, color=TEAL)
                else:
                    ax.barh(y, r.last_hour - r.positive_from_hour, left=r.positive_from_hour, height=.5, color=RED)
                    ax.plot(r.last_hour, y, marker="x", ms=9, mew=2, color=INK)
        ax.set_yticks(range(len(names)), names)

    draw(a, machines)
    a.set_title(f"Fault-label timeline, held-out machines (positive window = {H} h before a fault)")
    a.axvspan(lo, hi, color="#F2E8C9", zorder=0)
    a.set_xlim(-20, t.last_hour.max() + 30)
    draw(b, [zoom])
    b.set_xlim(lo, hi)
    b.set_ylim(-.6, .6)
    b.set_title(f"Shaded part of {zoom}, enlarged")
    b.set_xlabel("Operating hours")
    fig.legend(handles=[Patch(color=PALE, label="label 0: no fault within horizon"), Patch(color=RED, label="label 1: fault within horizon"),
                        Patch(facecolor="white", edgecolor=SLATE, hatch="////", label="censored: label unknown"),
                        Line2D([], [], marker="x", ls="", color=INK, label="fault"),
                        Line2D([], [], marker="|", ms=12, mew=2, ls="", color=TEAL, label="preventive maintenance")],
               loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(.5, -.08))
    fig.tight_layout()
    save(fig, "timeline")


def vibration(full, split):
    m = sorted(split["test"])[-1]
    g = full[(full.machine_id == m) & (full.operating_hours <= 1400)]
    fig, ax = plt.subplots(figsize=(10, 3.4))
    ax.plot(g.operating_hours, g.vibration, color=BLUE, lw=.9)
    for _, c in g.groupby("cycle"):
        end = c.iloc[-1]
        if end.maintenance_event != "none":
            fault = pd.notna(end.fault_date)
            ax.axvline(end.operating_hours, color=RED if fault else TEAL, ls="-" if fault else "--", lw=1.4)
    ax.legend(handles=[Line2D([], [], color=BLUE, label="vibration"), Line2D([], [], color=RED, label="fault and repair"),
                       Line2D([], [], color=TEAL, ls="--", label="preventive maintenance")], frameon=False, ncol=3, loc="upper left")
    ax.set_ylim(top=g.vibration.max() + .3)
    ax.set_title(f"Vibration resets after maintenance, machine {m}")
    ax.set_xlabel("Operating hours")
    ax.set_ylabel("Vibration")
    save(fig, "vibration")


def distributions(d, level):
    known = d.dropna(subset=["y"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for ax, col, title in zip(axes, ("vib_delta", "temp_delta"), ("Vibration rise since maintenance", "Temperature rise since maintenance")):
        bins = np.linspace(*known[col].quantile([.001, .999]), 45)
        ax.hist(known[known.y == 0][col], bins=bins, density=True, color="#9DAFC2", label="no fault within horizon")
        ax.hist(known[known.y == 1][col], bins=bins, density=True, color=RED, alpha=.75, label="fault within horizon")
        ax.set_title(title, fontsize=10)
        ax.set_yticks([])
    axes[0].axvline(level, color=INK, ls="--", lw=1.2)
    axes[0].text(level + .02, axes[0].get_ylim()[1] * .9, f"rule level {level:.2f}", fontsize=8.5)
    axes[0].set_ylabel("Share of readings (density)")
    axes[1].legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    save(fig, "distributions")


def pr_curve(B, te):
    known = te.dropna(subset=["y"])
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for key, (title, colour, style) in LINES.items():
        precision, recall, _ = precision_recall_curve(known.y, risk(B, key, known))
        ax.plot(recall, precision, color=colour, ls=style, lw=2, label=title)
    ax.axhline(known.y.mean(), color=SLATE, lw=.8)
    ax.text(1, known.y.mean() + .02, "share of positive rows", ha="right", fontsize=8.5, color=SLATE)
    ax.set(xlabel="Recall (share of at-risk rows found)", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.03))
    ax.set_title("Precision and recall on held-out machines (hourly rows)")
    ax.legend(frameon=False)
    save(fig, "pr_curve")


def architecture():
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.set(xlim=(0, 100), ylim=(0, 40))
    ax.axis("off")
    boxes = {"sim": (1, 25, "Simulator\nsimulate.py"), "raw": (21, 25, "Raw CSV\nnever edited"),
             "check": (41, 25, "Input checks\nvalidate()"), "feat": (61, 25, "Past-only features\nand labels"),
             "train": (81, 25, "Fit, calibrate,\nset alert level"), "model": (81, 5, "Saved model v2\n+ outlook table"),
             "plan": (55, 5, "Inspection plan\nfits tech hours"), "ui": (29, 5, "Dashboard / CLI\noffline replay"),
             "log": (3, 5, "Human decision\nand audit log")}
    for x, y, text in boxes.values():
        ax.add_patch(FancyBboxPatch((x, y), 17, 10, boxstyle="round,pad=0.3,rounding_size=1.2", fc="white", ec=TEAL, lw=1.6))
        ax.text(x + 8.5, y + 5, text, ha="center", va="center", fontsize=8.8)

    def arrow(p, q):
        ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.2))
    for x in (18.3, 38.3, 58.3, 78.3):
        arrow((x, 30), (x + 2.4, 30))
    arrow((89.5, 24.7), (89.5, 15.4))
    arrow((80.6, 10), (72.4, 10))
    arrow((54.6, 10), (46.4, 10))
    arrow((28.6, 11.5), (20.4, 11.5))
    arrow((20.4, 8), (28.6, 8))
    save(fig, "architecture")


def main():
    raw = pd.read_csv(DATA)
    B = load_model()
    full = build(read_trace(DATA)[0])
    d = label(full)
    summary_table(raw)
    timeline(full, B["split"])
    vibration(full, B["split"])
    distributions(d[d.machine_id.isin(B["split"]["train"])], B["rule_level"])
    pr_curve(B, d[d.machine_id.isin(B["split"]["test"])])
    architecture()
    print(pd.read_csv("reports/eda_summary.csv").to_string(index=False))
    print(f"labels: positive {(d.y == 1).sum()}, negative {(d.y == 0).sum()}, unknown {d.y.isna().sum()}")


if __name__ == "__main__":
    main()
