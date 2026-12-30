# ML-10 Workshop Machine Failure Forecaster
    pip install -r requirements.txt
    python simulate.py
    python train.py
    python schedule.py --hours 4       # viva: add --trace new_machine.csv
    python -m pytest -v test_project.py
    streamlit run app.py

Limits: synthetic data (the model learns the simulator's rules), few test faults, inspection assumed to
find a developing fault, no guarantee of preventing failures. config.yaml values are placeholders.

AI use: code drafted with Claude (Anthropic); add what you checked and changed.
