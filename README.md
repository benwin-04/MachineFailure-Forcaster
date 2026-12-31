# Workshop Machine Failure Forecaster (ML-10)

Warns a maintenance supervisor that a training machine is likely to fault within the next 24 operating hours, plans
inspections within technician hours, and records the supervisor's decision. It recommends inspection only. It never
controls machinery and cannot guarantee that a failure is prevented. All data is synthetic.

## Setup

Python 3.13.

```
python -m venv .venv
.venv\Scripts\activate          (Linux or macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

## Run, in this order

| Command | What it produces |
|---|---|
| `python simulate.py` | `data/raw/sensor_log.csv`, `data/MANIFEST.md`, `data/examples/` |
| `python train.py` | saved model, results, error analysis, label timeline |
| `python schedule.py --hours 4` | inspection replay within technician hours |
| `python policies.py` | alert policy comparison and cost sensitivity |
| `python robustness.py` | the experiment repeated on 10 simulated datasets |
| `python eda.py` | data summary and report figures |
| `python make_evidence.py` | test log and acceptance-test evidence |
| `streamlit run app.py` | the dashboard (offline replay) |

`python -m pytest -v` runs the tests on their own.

## Viva: the mentor's changes

- **New machine trace:** upload it in the dashboard sidebar, or `python schedule.py --trace path/to/file.csv`.
  It needs the columns `machine_id, timestamp, operating_hours, temperature, vibration, load, maintenance_event`
  (`fault_date` and `censoring_flag` are optional). `fault_date` is filled only on the row where the fault occurred.
  Try `data/examples/new_machine.csv` and `data/examples/worn_new_machine.csv`.
- **Different inspection hours:** `python schedule.py --hours 2`, or change "Technician hours today" in the dashboard.
- **Different horizon, machine count or budget:** edit `config.yaml`, then `python simulate.py` and `python train.py`.
  The programs refuse a model trained with an older horizon, machine count, seed or split.
  The report and some tests assume the current values, so regenerate the evidence afterwards.

## Files

| Path | Contents |
|---|---|
| `SRS.pdf`, `final_report.pdf` | requirements and report (editable copies in `docs/`) |
| `core.py` | input checks, features, labels, scoring, applicability limits, inspection plan |
| `simulate.py`, `train.py`, `schedule.py` | data, models, scheduling |
| `app.py`, `.streamlit/config.toml` | dashboard and colour theme |
| `test_project.py` | tests named after the requirement they check |
| `docs/traceability.md` | requirement-to-test mapping |
| `docs/feature_ledger.csv` | what each feature uses and when it is available |
| `docs/demo_script.md` | plan for the 3 to 5 minute demonstration |
| `reports/` | results tables, figures, logs, screenshots |

## Known limits

- A simple rule on the rise in vibration does about as well as the classifier on this simulator (see the report).
- Averaging windows count rows, so readings are assumed to be hourly.
- For a trace that starts after wear has begun, the "rise since maintenance" understates the wear.
- The audit log is a local CSV file with no access control or tamper protection.
