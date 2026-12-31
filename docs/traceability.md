# Requirement-to-test mapping

| Requirement | Implemented in | Tests (test_project.py) | Evidence |
|---|---|---|---|
| FR-01 horizon, resets, at-risk rows | core.build, core.label, core.validate | test_fr01_\*, test_at01_\* | label_timeline.csv, timeline.png |
| FR-02 baseline, classifier, other method | train.fit | test_fr02_\* | results.csv, robustness.csv |
| FR-03 held-out evaluation, false alarms per day | train.split_machines, core.evaluate | test_fr03_\* | results.csv, error_by_subset.csv |
| FR-04 scheduling in technician hours | schedule.replay, policies.py | test_fr04_\*, test_at03_\* | schedule.csv, policies.csv |
| FR-05 alerts with lead time, confidence, factors | app.py, core.outlook, core.factors | test_fr05_\* | screenshot 01 |
| NFR-01 no post-fault data in features | core.build | test_nfr01_\* | test_log.txt |
| NFR-02 no claim of guaranteed prevention | app.py, README | test_nfr02_\* | screenshot 01 |
| NFR-03 override, audit, offline replay | core.plan, app.py, schedule.py | test_nfr03_\* | screenshot 02 |
| AT-01 reset boundary | core.build | test_at01_\* | acceptance_evidence.txt |
| AT-02 new machine | core.limits, core.assessable | test_at02_\* | acceptance_evidence.txt, screenshot 03 |
| AT-03 reduced capacity | schedule.py | test_at03_\* | acceptance_evidence.txt, screenshot 04 |
| T6 input handling, saved model version | core.validate, core.load_model | test_t6_\*, test_viva_\* | test_log.txt |
