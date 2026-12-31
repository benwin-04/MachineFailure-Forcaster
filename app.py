"""Inspection board: offline replay of recorded traces with alerts, reasons and human override."""
import html, os, time
import altair as alt, pandas as pd, streamlit as st
from core import *
from schedule import capacity

st.set_page_config(page_title="Workshop fault forecaster", page_icon="🔧", layout="wide")

INK, TEAL, RED, AMBER, GREEN, SLATE, BLUE = "#102A43", "#0B6E75", "#C62F2F", "#9A5B00", "#1E7447", "#52667A", "#2F6690"
STATES = {  # text colour, lit lamp (None = all dark)
    "Inspect today": (RED, "red"), "Waiting for technician": (AMBER, "amber"), "No alert": (GREEN, "green"),
    "Cannot assess": (SLATE, None), "Skipped by reviewer": (SLATE, None)}
LAMPS = {"red": "#FF5A52", "amber": "#FFB020", "green": "#3DDC84"}
KIND = {"6": "average, last 6 h", "24": "average, last 24 h", "std": "variation, last 24 h", "delta": "rise since maintenance"}
NAMES = {"age": "Hours since maintenance", "load": "Current load", "load_24": "Average load, last 24 h",
         "missing_6": "Share of missing readings",
         **{f"{p}_{s}": f"{n} {t}" for p, n in (("vib", "Vibration"), ("temp", "Temperature")) for s, t in KIND.items()}}
LOG = os.environ.get("AUDIT_LOG", "reports/audit_log.csv")
COLUMNS = "time trace machine hour risk model recommended action decision reason".split()

st.markdown("""<style>
.block-container{padding-top:2.5rem;max-width:1240px}
h1,h2,h3,.name,.risk{font-family:Bahnschrift,'DIN Alternate','Barlow Semi Condensed','Source Sans Pro',sans-serif}
.replay{display:inline-block;background:#102A43;color:#fff;border-radius:4px;padding:2px 10px;margin-right:8px;font-weight:600}
.board{display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:14px;margin:8px 0 6px}
.machine{display:flex;gap:14px;background:#fff;border:1px solid #C3CDD8;border-top:5px solid var(--state);border-radius:8px;padding:14px}
.lamps{display:flex;flex-direction:column;gap:6px;background:#102A43;border-radius:16px;padding:7px;align-self:center}
.lamps i{display:block;width:18px;height:18px;border-radius:50%;background:#2C4763}
.lamps i.on{background:var(--lamp);box-shadow:0 0 9px var(--lamp)}
.name{font-size:1.15rem;font-weight:700;line-height:1.2}
.risk{font-size:2.5rem;font-weight:700;line-height:1.1}
.state{color:var(--state);font-weight:700}
.note{font-size:.85rem;color:#52667A}
</style>""", unsafe_allow_html=True)


def read_log():
    if not os.path.exists(LOG):
        return pd.DataFrame(columns=COLUMNS)
    log = pd.read_csv(LOG)
    if list(log.columns) != COLUMNS:          # written by an older version: keep it aside
        os.replace(LOG, f"{LOG}.{int(time.time())}.old")
        return pd.DataFrame(columns=COLUMNS)
    return log


def pct(p):
    return "<1%" if p < .01 else f"{p:.0%}"


def card(machine, p, state, note):
    colour, lit = STATES[state]
    lamps = "".join(f'<i class="on" style="--lamp:{v}"></i>' if k == lit else "<i></i>" for k, v in LAMPS.items())
    value = "no data" if state == "Cannot assess" else pct(p)
    return (f'<div class="machine" style="--state:{colour}"><div class="lamps">{lamps}</div><div>'
            f'<div class="name">{html.escape(machine)}</div><div class="risk">{value}</div>'
            f'<div class="state">{state}</div><div class="note">{note}</div></div></div>')


def trend(data, field, title, colour, resets, height, level=None, domain=None):
    x = alt.X("operating_hours:Q", title="Operating hours", scale=alt.Scale(zero=False, nice=False))
    y = alt.Y(f"{field}:Q", title=title, scale=alt.Scale(domain=domain) if domain else alt.Scale(zero=False))
    layers = [alt.Chart(data).mark_line(color=colour, strokeWidth=2, invalid="break-paths-show-domains").encode(
        x=x, y=y, tooltip=[alt.Tooltip("operating_hours:Q", title="Hour"), alt.Tooltip(f"{field}:Q", title=title, format=".2f")])]
    if resets:
        layers.append(alt.Chart(pd.DataFrame({"operating_hours": resets})).mark_rule(
            color=SLATE, strokeDash=[2, 3]).encode(x=x))
    if level is not None:
        mark = pd.DataFrame({"y": [level], "text": [f"Alert level {level:.0f}%"], "x": [data.operating_hours.min()]})
        layers.append(alt.Chart(mark).mark_rule(color=RED, strokeDash=[6, 4], strokeWidth=1.5).encode(y="y:Q"))
        layers.append(alt.Chart(mark).mark_text(color=RED, align="left", dy=-7).encode(x="x:Q", y="y:Q", text="text:N"))
    return alt.layer(*layers).properties(height=height)


# ---------- trace selection ----------
st.sidebar.header("Offline replay")
up = st.sidebar.file_uploader("Machine trace (CSV)", type="csv", help="Same columns as data/raw/sensor_log.csv")
try:
    B = load_model()
    if up is not None:
        up.seek(0)
    raw, notes = read_trace(up if up is not None else DATA)
    if up is None:
        raw = raw[raw.machine_id.isin(B["split"]["test"])]
    name = getattr(up, "name", "uploaded trace") if up is not None else "sensor_log.csv"
    lo, hi = int(raw.operating_hours.min()), int(raw.operating_hours.max())
    jumps = {f"{r.machine_id}: 5 h before its fault at hour {int(r.operating_hours)}": max(lo, int(r.operating_hours) - 5)
             for r in raw[raw.fault_date.notna()].sort_values("operating_hours").itertuples()}
    jumps["End of trace"] = hi
    choice = st.sidebar.selectbox("Jump to a recorded moment", list(jumps))
    hour = st.sidebar.slider("Operating hour", lo, hi, jumps[choice], key=f"h-{name}-{choice}") if lo < hi else hi
    hours = st.sidebar.number_input("Technician hours today", 0.0, 24.0, float(C["tech_hours"]), 1.0)
    d = build(raw[raw.operating_hours <= hour])
    latest = d.groupby("machine_id").tail(1)
    latest = latest.assign(p=risk(B, "classifier", latest))
except (TraceError, ModelError) as e:
    st.error(str(e))
    st.stop()
except Exception as e:                       # anything unforeseen still gets a readable message
    st.error(f"Could not process this trace ({type(e).__name__}: {e}). Check it against data/raw/sensor_log.csv.")
    st.stop()
st.sidebar.caption(f"One inspection takes {C['hours_per_inspection']} h. Model {B['version']}, trained {B['trained_at'][:10]}.")

# ---------- today's plan ----------
thr, slots = B["thr"]["classifier"], capacity(hours)
machines = list(latest.machine_id)
history = {m: d[d.machine_id == m] for m in machines}
can = {m: assessable(history[m]) for m in machines}
caveats = {m: limits(B, history[m]) for m in machines}
score = dict(zip(latest.machine_id, latest.p))
at_hour = dict(zip(latest.machine_id, latest.operating_hours))

log = read_log()
last_action = {}
for r in log[(log.trace == name) & (log.model == B["version"])].itertuples():
    if str(r.machine) in at_hour and float(r.hour) == float(at_hour[str(r.machine)]):
        last_action[str(r.machine)] = (r.action, r.decision)
decisions = {m: decision for m, (action, decision) in last_action.items() if action == "Override"}
recommended = plan(machines, latest.p, thr, slots, can)
state = plan(machines, latest.p, thr, slots, can, decisions)
order = sorted(machines, key=lambda m: (list(STATES).index(state[m]), -score[m]))

# ---------- board ----------
st.title("Workshop fault forecaster")
st.markdown(f'<span class="replay">Offline replay</span> {html.escape(name)}, up to operating hour {hour}. '
            "Recommends inspection only and cannot guarantee that a failure is prevented.", unsafe_allow_html=True)
for note in notes:
    st.info(note)
count = list(state.values()).count
used = count("Inspect today")
for col, title, value in zip(st.columns(4), ("To inspect today", "Waiting for a technician", "Free inspection slots", "Cannot assess"),
                             (used, count("Waiting for technician"), max(slots - used, 0), count("Cannot assess"))):
    col.metric(title, value, border=True)
cards = [card(m, score[m], state[m], ("Changed by reviewer" if m in decisions else
                                      "Limited confidence" if caveats[m] else "Within tested conditions")) for m in order]
st.markdown(f'<div class="board">{"".join(cards)}</div>', unsafe_allow_html=True)
st.caption(f"The percentage is the estimated risk of a fault within {H} operating hours. Alert level: {thr:.0%}.")
if "flash" in st.session_state:
    st.success(st.session_state.pop("flash"))

# ---------- one machine ----------
st.subheader("Machine details")
m = st.radio("Machine", order, horizontal=True, label_visibility="collapsed", key="machine")
row = latest[latest.machine_id == m]
r = row.iloc[0]
hist = history[m].tail(240)
resets = hist[(hist.age == 0) & (hist.cycle > 0)].operating_hours.tolist()
left, right = st.columns([3, 2], gap="large")
with left:
    chart = hist[["operating_hours", "vibration", "temperature"]].assign(risk=risk(B, "classifier", hist) * 100)
    st.altair_chart(trend(chart, "risk", "Estimated risk (%)", TEAL, resets, 250, level=thr * 100, domain=[0, 100]), width="stretch")
    st.altair_chart(trend(chart, "vibration", "Vibration", BLUE, resets, 170), width="stretch")
    st.altair_chart(trend(chart, "temperature", "Temperature", BLUE, resets, 170), width="stretch")
    st.caption("Last 240 readings. Dotted vertical lines mark a maintenance or fault reset. Gaps are missing readings.")
with right:
    st.markdown(f'<div class="state" style="--state:{STATES[state[m]][0]};font-size:1.4rem">{html.escape(m)}: {state[m]}</div>',
                unsafe_allow_html=True)
    if can[m]:
        band = outlook(B, r.p)
        low, high = band["range"]
        st.markdown(f"**Confidence:** in validation, readings scored like this were followed by a fault within {H} h "
                    f"**{pct(band['rate'])}** of the time (95% range {pct(low)} to {pct(high)}, "
                    f"{band['cycles']} maintenance cycles).")
        if r.p >= thr and band["lead"]:
            q1, q2, q3 = band["lead"]
            st.markdown(f"**Lead time:** when a fault did follow, it usually came **{q1:.0f} to {q3:.0f} operating hours** "
                        f"later (middle value {q2:.0f} h).")
        else:
            st.markdown("**Lead time:** no warning at this score.")
        st.markdown("**What is raising the estimate**")
        top = factors(B, row) if r.p >= .01 else []
        for f in top:
            places = 0 if f == "age" else 2
            st.markdown(f"- {NAMES[f]}: {r[f]:.{places}f} (typical {B['median'][f]:.{places}f})")
        if not top:
            st.markdown("No reading is raising the risk much.")
        st.caption("These are model factors, not proven causes.")
        if pd.notna(r.vib_delta):
            side = "above" if r.vib_delta >= B["rule_level"] else "below"
            way = "above" if r.vib_delta >= 0 else "below"
            st.markdown(f"**Cross-check:** vibration is {abs(r.vib_delta):.2f} {way} its level after the last reset. "
                        f"The simple rule alerts at a rise of {B['rule_level']:.2f}, so this is {side} it.")
    else:
        st.markdown("**Cannot assess:** there are no recent sensor readings. Check the sensor or inspect by hand.")
    if caveats[m]:
        st.warning("**Limits on this estimate**\n\n" + "\n".join(f"- {w}" for w in caveats[m]))

    flagged = recommended[m] in ("Inspect today", "Waiting for technician")
    with st.form(f"review-{m}-{r.operating_hours}", clear_on_submit=True):
        st.markdown(f"**Your decision** (model says: {recommended[m].lower()})")
        why = st.text_input("Reason", help="Required to override. Do not enter names.")
        a, b = st.columns(2)
        accept = a.form_submit_button("Accept", width="stretch", type="primary")
        override = b.form_submit_button("Override: skip" if flagged else "Override: inspect", width="stretch")
    if override and not why.strip():
        st.error("Add a reason to override.")
    elif accept or override:
        action = "Override" if override else "Accept"
        inspect = flagged != override            # overriding flips the recommendation
        entry = dict(time=pd.Timestamp.now().isoformat(timespec="seconds"), trace=name, machine=m, hour=r.operating_hours,
                     risk=round(float(r.p), 4), model=B["version"], recommended=recommended[m], action=action,
                     decision="Inspect" if inspect else "Do not inspect", reason=why.strip())
        os.makedirs(os.path.dirname(LOG) or ".", exist_ok=True)
        pd.DataFrame([entry], columns=COLUMNS).to_csv(LOG, mode="a", header=not os.path.exists(LOG), index=False)
        st.session_state["flash"] = f"{action} saved to the audit log for {m}."
        st.rerun()

with st.expander("Audit log"):
    if len(log):
        st.dataframe(log.tail(20), hide_index=True)
    else:
        st.write("No decisions yet. Accept or override a recommendation to start the log.")
