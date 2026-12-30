import os, joblib, pandas as pd, streamlit as st
from core import *

st.set_page_config(page_title="Workshop fault forecaster", layout="wide")
st.title("Workshop fault forecaster")
st.caption("Offline replay. Recommends inspection only; it cannot guarantee that a failure is prevented.")
B = joblib.load("models/model_v1.joblib")
up = st.sidebar.file_uploader("Machine trace (CSV)", type="csv")
try:
    raw = pd.read_csv(up or "data/raw/sensor_log.csv")
    if up is None: raw = raw[raw.machine_id.isin(B["split"]["test"])]
    hour = st.sidebar.slider("Replay up to operating hour", int(raw.operating_hours.min()), int(raw.operating_hours.max()), int(raw.operating_hours.max()))
    d = build(raw[raw.operating_hours <= hour])
except Exception as e:
    st.error(f"Could not read this trace: {e}. Use the same columns as data/raw/sensor_log.csv."); st.stop()
cap = int(st.sidebar.number_input("Technician hours today", 0.0, 24.0, float(C["tech_hours"])) // C["hours_per_inspection"])
latest = d.groupby("machine_id").tail(1)
latest = latest.assign(p=risk(B, "classifier", latest)).sort_values("p", ascending=False)
thr, used = B["thr"]["classifier"], 0
for i, r in latest.iterrows():
    flag = r.p >= thr; pick = flag and used < cap; used += pick
    w = limits(B, d[d.machine_id == r.machine_id])
    status = "Inspect today" if pick else "Over capacity" if flag else "No alert"
    with st.expander(f"{r.machine_id}: {status}, estimated risk {r.p:.0%} within {H} operating hours", expanded=flag):
        st.write(f"Typical warning time in validation: {B['lead']['classifier']:.0f} operating hours")
        st.write("Confidence: " + ("limited" if w else "within tested conditions"))
        for x in w: st.warning(x)
        st.write("Model factors (not proven causes): " + (", ".join(factors(B, latest.loc[[i]])) or "none stand out"))
        why = st.text_input("Reason", key=f"why{r.machine_id}")
        for col, act in zip(st.columns(2), ("Accept", "Override")):
            if col.button(act, key=act+r.machine_id):
                pd.DataFrame([dict(time=pd.Timestamp.now(), machine=r.machine_id, hour=r.operating_hours, risk=r.p, model=B["version"], action=act, reason=why)]).to_csv(
                    "reports/audit_log.csv", mode="a", header=not os.path.exists("reports/audit_log.csv"), index=False)
                st.success(f"{act} saved to the audit log")
