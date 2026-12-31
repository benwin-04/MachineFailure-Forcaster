"""Requirement tests. Names start with the requirement or acceptance case they check."""
import os, subprocess, sys
import numpy as np, pandas as pd, pytest
import core
from core import *
from schedule import capacity, replay, summary

B = load_model()
raw = read_trace(DATA)[0]
full = build(raw)
d = label(full)
test_ids = B["split"]["test"]
one = raw[raw.machine_id == test_ids[0]]
test_rows = d[d.machine_id.isin(test_ids)]
SENSORS = ["temperature", "vibration", "load"]


def new_machine(rows=60):
    return validate(pd.read_csv("data/examples/new_machine.csv").head(rows))[0]


def test_fr01_labels_follow_the_horizon():
    failed = d[d.failed]
    assert (failed[failed.y == 1].to_end <= H).all() and (failed[failed.y == 0].to_end > H).all()
    assert d.fault_date.isna().all()          # fault rows are not at-risk examples


def test_fr01_censored_tail_is_unknown_not_negative():
    censored = d[~d.failed]
    assert censored[censored.to_end < H].y.isna().all()
    assert (censored[censored.to_end >= H].y == 0).all()


def test_at01_every_reset_starts_fresh_features():
    f = full[full.machine_id == test_ids[0]]
    starts = f[(f.age == 0) & (f.cycle > 0)]
    assert len(starts) == f.cycle.nunique() - 1 > 0
    seen = starts.dropna(subset=["vibration"])
    assert np.allclose(seen.vib_24, seen.vibration) and np.allclose(seen.vib_delta, 0)


def test_at01_readings_before_a_reset_do_not_cross_it():
    reset_hour = full[(full.machine_id == test_ids[0]) & (full.cycle == 1)].operating_hours.iloc[0]
    changed = one.copy()
    changed.loc[changed.operating_hours < reset_hour, SENSORS] = [999, 999, .9]
    def after(x):
        f = build(x)
        return f[f.operating_hours >= reset_hour][FEATURES].reset_index(drop=True)
    pd.testing.assert_frame_equal(after(one), after(changed))


def test_nfr01_future_readings_do_not_change_features():
    changed = one.copy()
    changed.iloc[500:, changed.columns.get_indexer(SENSORS)] = [999, 999, .9]
    pd.testing.assert_frame_equal(build(one).head(500)[FEATURES], build(changed).head(500)[FEATURES])


def test_nfr01_post_fault_readings_do_not_reach_pre_fault_features():
    fault_hour = one[one.fault_date.notna()].operating_hours.iloc[0]
    changed = one.copy()
    changed.loc[changed.operating_hours > fault_hour, SENSORS] = [999, 999, .9]
    def before(x):
        f = build(x)
        return f[f.operating_hours <= fault_hour][FEATURES].reset_index(drop=True)
    pd.testing.assert_frame_equal(before(one), before(changed))


def test_fr02_baseline_classifier_and_other_methods_give_probabilities():
    for name in ("usage_age", "vib_rule", "classifier", "isolation_forest"):
        p = risk(B, name, test_rows)
        assert len(p) == len(test_rows) and ((p >= 0) & (p <= 1)).all()
    assert not set(FEATURES) & {"fault_date", "censoring_flag", "y", "to_end", "failed"}


def test_fr03_machines_are_held_out_and_false_alarms_reported():
    parts = [set(v) for v in B["split"].values()]
    assert not (parts[0] & parts[1]) and not (parts[0] & parts[2]) and not (parts[1] & parts[2])
    assert "false_alarms_per_day" in pd.read_csv("reports/results.csv").columns


@pytest.mark.parametrize("hours", [0, 2, 4, 6])
def test_fr04_daily_inspections_fit_technician_hours(hours):
    picks = replay(test_rows, risk(B, "classifier", test_rows), B["thr"]["classifier"], hours)
    assert picks.empty or picks.groupby("day").size().max() <= capacity(hours)


def test_at03_less_capacity_never_catches_more():
    p = risk(B, "classifier", test_rows)
    missed = [summary(test_rows, replay(test_rows, p, B["thr"]["classifier"], h), h)["faults_missed"] for h in (6, 4, 2, 0)]
    assert missed == sorted(missed)
    assert missed[-1] == len(test_rows[test_rows.failed][["machine_id", "cycle"]].drop_duplicates())


def test_at02_new_machine_states_its_limits():
    w = limits(B, build(new_machine()))
    assert "No failure history for this machine" in w
    assert "Machine was not part of the data used to build the model" in w


def test_at02_no_sensor_data_is_not_shown_as_safe():
    silent = new_machine().assign(vibration=np.nan, temperature=np.nan)
    f = build(silent)
    assert not assessable(f)
    assert plan(["NEW-01"], [0.001], 0.1, 3, {"NEW-01": False}) == {"NEW-01": "Cannot assess"}


def test_fr05_alert_has_confidence_lead_time_and_factors():
    p = risk(B, "classifier", test_rows)
    row = test_rows.iloc[[int(np.argmax(p))]]
    band = outlook(B, p.max())
    assert 0 <= band["range"][0] <= band["rate"] <= band["range"][1] <= 1
    assert 0 < band["lead"][0] <= band["lead"][2] <= H
    assert factors(B, row)


def test_nfr03_human_override_changes_the_plan():
    score, can = [.9, .5, .01], {"A": True, "B": True, "C": True}
    assert plan("ABC", score, .1, 1, can) == {"A": "Inspect today", "B": "Waiting for technician", "C": "No alert"}
    skipped = plan("ABC", score, .1, 1, can, {"A": "Do not inspect"})
    assert skipped["A"] == "Skipped by reviewer" and skipped["B"] == "Inspect today"
    assert plan("ABC", score, .1, 1, can, {"C": "Inspect"})["C"] == "Inspect today"


def test_nfr03_dashboard_writes_the_audit_log(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    log = tmp_path / "audit.csv"
    monkeypatch.setenv("AUDIT_LOG", str(log))
    at = AppTest.from_file("app.py", default_timeout=120).run()
    assert not at.exception
    button = lambda: {b.label: b for b in at.button}["Override: skip"]
    button().click().run()
    assert at.error and not log.exists()            # a reason is required
    at.text_input[0].input("checked by hand")
    button().click().run()
    entry = pd.read_csv(log).iloc[0]
    assert (entry.action, entry.decision, entry.reason) == ("Override", "Do not inspect", "checked by hand")


def test_nfr02_dashboard_states_it_cannot_guarantee_prevention(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("AUDIT_LOG", str(tmp_path / "audit.csv"))
    at = AppTest.from_file("app.py", default_timeout=120).run()
    text = " ".join(x.value for x in at.markdown)
    assert "Recommends inspection only and cannot guarantee that a failure is prevented" in text


@pytest.mark.parametrize("change, message", [
    (lambda x: x.drop(columns="vibration"), "Missing column"),
    (lambda x: x.assign(load="high"), "not a number"),
    (lambda x: x.assign(vibration=-1.0), "negative"),
    (lambda x: x.assign(maintenance_event="oiled"), "Unknown maintenance_event"),
    (lambda x: x.head(0), "no rows"),
    (lambda x: pd.concat([x, x.head(1)]), "same machine_id"),
], ids=["missing-column", "text-in-load", "negative-vibration", "unknown-event", "empty-file", "duplicate-row"])
def test_t6_bad_input_gives_a_clear_message(change, message):
    with pytest.raises(TraceError, match=message):
        validate(change(one.head(50)))


def test_t6_blank_maintenance_event_means_none():
    cleaned = validate(one.head(50).assign(maintenance_event=np.nan))[0]
    assert (cleaned.maintenance_event == "none").all() and build(cleaned).cycle.nunique() == 1


def test_t6_model_is_refused_after_config_changes(monkeypatch):
    monkeypatch.setitem(core.C, "horizon", H + 1)
    with pytest.raises(ModelError, match="horizon"):
        load_model()


def test_viva_trace_named_like_the_default_file_still_runs(tmp_path):
    path = tmp_path / "new_sensor_log.csv"
    pd.read_csv("data/examples/worn_new_machine.csv").to_csv(path, index=False)
    run = subprocess.run([sys.executable, "schedule.py", "--trace", str(path), "--hours", "4", "--out", str(tmp_path)],
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    assert "NEW-02" in run.stdout and (tmp_path / "new_sensor_log_schedule.csv").exists()
