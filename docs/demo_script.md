# Demonstration plan (about 4 minutes)

Before recording: run `python train.py`, then `streamlit run app.py`. Delete `reports/audit_log.csv` if it exists.

| Time | Show | Say |
|---|---|---|
| 0:00 | Dashboard, first view | The user, the 24-hour target, inspection only, offline replay |
| 0:30 | Machine card M17 and its details | Risk, validation confidence range, lead time, factors, cross-check |
| 1:15 | Technician hours 6 to 2 | One machine now waits; say what that risks |
| 1:45 | Override with a reason, open the audit log | The plan changes and the decision is recorded |
| 2:15 | Upload `data/examples/new_machine.csv` | Applicability limits for a machine with no history (AT-02) |
| 2:45 | Terminal: `python schedule.py --hours 2` | Missed faults and cost against technician hours (AT-03) |
| 3:15 | `reports/results.csv`, `reports/robustness.csv` | The simple vibration rule matches the classifier; why that matters |
| 3:45 | `python -m pytest -v` | Tests are named after the requirements |
