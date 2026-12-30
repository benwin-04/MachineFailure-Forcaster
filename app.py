import html, os, joblib, pandas as pd, streamlit as st
from core import *

st.set_page_config(page_title="Workshop fault forecaster", page_icon="🔧", layout="wide")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow:wght@400;600;700&display=swap');
h1,h2,h3,.card{font-family:'Barlow',sans-serif}
.block-container{padding-top:3rem;max-width:1200px}
.card{border:1px solid rgba(128,128,128,.3);border-top:6px solid var(--c);border-radius:6px;padding:12px 16px;margin-bottom:8px}
.card b{font-size:1.2rem}.card .risk{font-size:2.8rem;font-weight:700;line-height:1.1}
.card small{display:block;opacity:.75}.card .state{color:var(--c);font-weight:600}
</style>""", unsafe_allow_html=True)

B = joblib.load("models/model_v1.joblib"); LOG = "reports/audit_log.csv"
KIND = {"6": "average, last 6 h", "24": "average, last 24 h", "std": "variation, last 24 h", "delta": "rise since maintenance"}
NAMES = {"age": "Hours since maintenance", "load": "Current load", "load_24": "Average load, last 24 h", "missing_6": "Share of missing readings",
         **{f"{p}_{s}": f"{n} {t}" for p, n in (("vib", "Vibration"), ("temp", "Temperature")) for s, t in KIND.items()}}

st.sidebar.header("Offline replay")
up = st.sidebar.file_uploader("Machine trace (CSV)", type="csv")
try:
    raw = pd.read_csv(up or "data/raw/sensor_log.csv")
    if up is None: raw = raw[raw.machine_id.isin(B["split"]["test"])]
    lo, hi = int(raw.operating_hours.min()), int(raw.operating_hours.max())
    jumps = {f"{r.machine_id}: 5 h before fault at hour {r.operating_hours}": max(lo, int(r.operating_hours) - 5)
             for r in raw[raw.fault_date.notna()].sort_values("operating_hours").itertuples()}
    jumps["End of trace"] = hi
    choice = st.sidebar.selectbox("Jump to a recorded moment", list(jumps))
    hour = st.sidebar.slider("Operating hour", lo, hi, jumps[choice], key=f"h{choice}") if lo < hi else hi
    d = build(raw[raw.operating_hours <= hour])
except Exception as e:
    st.error(f"Could not read this trace: {e}. Use the same columns as data/raw/sensor_log.csv."); st.stop()
hours = st.sidebar.number_input("Technician hours today", 0.0, 24.0, float(C["tech_hours"]), 1.0)

latest = d.groupby("machine_id").tail(1)
latest = latest.assign(p=risk(B, "classifier", latest)).sort_values("p", ascending=False)
thr, cap = B["thr"]["classifier"], int(hours // C["hours_per_inspection"])
flagged = int((latest.p >= thr).sum())

st.title("Workshop fault forecaster")
st.caption(f"Operating hour {hour}. Only readings up to this hour are used. Recommends inspection only and cannot guarantee that a failure is prevented.")
for col, label_, value in zip(st.columns(3), ("Machines needing inspection", "Inspections possible today", "Waiting for a technician"),
                              (flagged, cap, max(flagged - cap, 0))):
    col.metric(label_, value)

pct = lambda p: "<1%" if p < .01 else f"{p:.0%}"
cols = st.columns(4)
for i, r in enumerate(latest.itertuples()):
    state, color = (("Inspect today", "#E5484D") if i < cap else ("Waiting for technician", "#D98E04")) if r.p >= thr else ("No alert", "#30A46C")
    note = "Limited confidence" if limits(B, d[d.machine_id == r.machine_id]) else "Within tested conditions"
    cols[i % 4].markdown(f'<div class="card" style="--c:{color}"><b>{html.escape(str(r.machine_id))}</b><div class="risk">{pct(r.p)}</div>'
                         f'<span class="state">{state}</span><small>{note}</small></div>', unsafe_allow_html=True)
st.caption(f"Risk of a fault within {H} operating hours. Alert level: {thr:.0%}.")

st.divider()
m = st.radio("Machine details", latest.machine_id.tolist(), horizontal=True, key=f"m{hour}")
row = latest[latest.machine_id == m]; r = row.iloc[0]
hist = d[d.machine_id == m].tail(240).set_index("operating_hours")
left, right = st.columns([3, 2], gap="large")
with left:
    st.subheader("Risk trend")
    st.line_chart(pd.DataFrame({"Estimated risk %": risk(B, "classifier", hist) * 100, "Alert level %": thr * 100}, index=hist.index), color=["#E5484D", "#8B8D98"])
    a, b = st.columns(2)
    a.caption("Vibration"); a.line_chart(hist[["vibration"]], height=200)
    b.caption("Temperature"); b.line_chart(hist[["temperature"]], height=200, color="#D98E04")
with right:
    st.subheader("What is driving the estimate")
    top = factors(B, row) if r.p >= .01 else []
    for f in top:
        st.markdown(f"**{NAMES[f]}:** {r[f]:.2f} (typical {B['median'][f]:.2f})")
    if not top: st.write("No reading is raising the risk much.")
    st.caption("These are model factors, not proven causes.")
    for w in limits(B, d[d.machine_id == m]): st.warning(w)
    st.write(f"Typical warning time in validation: {B['lead']['classifier']:.0f} operating hours")
    with st.form(f"review{m}{hour}", clear_on_submit=True):
        why = st.text_input("Reason")
        a, b = st.columns(2)
        accept, override = a.form_submit_button("Accept"), b.form_submit_button("Override")
        if override and not why.strip(): st.error("Add a reason to override.")
        elif accept or override:
            act = "Accept" if accept else "Override"
            pd.DataFrame([dict(time=pd.Timestamp.now(), machine=m, hour=r.operating_hours, risk=r.p, model=B["version"], action=act, reason=why)]).to_csv(
                LOG, mode="a", header=not os.path.exists(LOG), index=False)
            st.success(f"{act} saved to the audit log")

with st.expander("Audit log"):
    if os.path.exists(LOG): st.dataframe(pd.read_csv(LOG).tail(10), hide_index=True)
    else: st.write("No decisions yet. Accept or override a recommendation to start the log.")
