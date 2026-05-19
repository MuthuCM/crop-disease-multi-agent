from __future__ import annotations
from dotenv import load_dotenv

load_dotenv()

from pipeline import run_pipeline


def main() -> None:
    print("=" * 60)
    print("Multi-Agent Crop Disease Detection and Advisory System")
    print("=" * 60)

    states = run_pipeline()

    for state in states:
        plan = state.treatment_plan
        eval_res = state.evaluation_result
        top_disease = plan.top_diseases[0].disease_name if plan and plan.top_diseases else "N/A"
        print(f"\nCase: {state.case_id}")
        print(f"  Crop         : {plan.crop if plan else 'N/A'}")
        print(f"  Top Disease  : {top_disease}")
        print(f"  Safety Class : {plan.pesticide_safety_class if plan else 'N/A'}")
        print(f"  Iterations   : {state.iteration}")
        print(f"  Eval Score   : {eval_res.score if eval_res else 'N/A'}/100")
        print(f"  Result       : {'PASS' if state.passed else 'FAIL'}")

    print("\nHTML report opened in browser.")
    print("=" * 60)


if __name__ == "__main__":
    main()
