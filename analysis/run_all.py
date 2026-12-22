"""Run the whole P5 analysis (about 90 seconds):  python -m analysis.run_all"""
from analysis import cost_benefit, error_cases, feature_effects, slices

if __name__ == "__main__":
    for step in (feature_effects, slices, error_cases, cost_benefit):      # cost_benefit reads feature_effects' table
        print(f"===== {step.__name__} =====", flush=True)
        step.main()
