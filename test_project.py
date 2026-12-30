import joblib, numpy as np, pandas as pd
from core import *
from schedule import replay

raw = pd.read_csv("data/raw/sensor_log.csv"); B = joblib.load("models/model_v1.joblib")
one = raw[raw.machine_id == B["split"]["test"][0]]

def test_at01_reset():
    d = build(one); first = d[(d.cycle > 0) & (d.age == 0) & d.vibration.notna()].iloc[0]
    assert first.vib_24 == first.vibration

def test_at02_new_machine():
    new = one.head(40).assign(machine_id="NEW", fault_date=np.nan)
    assert "No failure history for this machine" in limits(B, build(new))

def test_at03_less_capacity():
    d = label(build(raw[raw.machine_id.isin(B["split"]["test"])])); p = risk(B, "classifier", d)
    low = replay(d, p, B["thr"]["classifier"], C["hours_per_inspection"])
    assert low.empty or low.groupby("day").size().max() <= 1

def test_nfr01_no_future_leakage():
    changed = one.copy(); changed.iloc[500:, changed.columns.get_indexer(["vibration","temperature","load"])] = 999
    pd.testing.assert_frame_equal(build(one).head(500)[FEATURES], build(changed).head(500)[FEATURES])
