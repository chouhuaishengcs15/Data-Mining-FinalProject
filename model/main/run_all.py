"""Run the whole P3 pipeline in order (about 10 minutes on a laptop).

    python -m model.main.run_all

1. tune.py            hyperparameter search for A, B, C + Set C tuning curves (dev data only)
2. ablation.py        A / B / C ablation, leave-one-group-out, OOF predictions, thresholds
3. model_family.py    supporting check for the model choice
4. final_test.py      refit on 2021-2024, evaluate once on 2025
5. pipeline_figure.py method flow chart
"""
from model.main import ablation, final_test, model_family, pipeline_figure, tune

if __name__ == "__main__":
    for step in (tune, ablation, model_family, final_test, pipeline_figure):
        print(f"===== {step.__name__} =====", flush=True)
        step.main()
