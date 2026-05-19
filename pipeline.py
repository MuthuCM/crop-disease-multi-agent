from __future__ import annotations
import json
import os
import webbrowser
from concurrent.futures import ThreadPoolExecutor, Future
from datetime import datetime
from agents.orchestrator import CropDiseaseOrchestrator
from models.schemas import AgentState

_DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
_SAMPLE_INPUT = os.path.join(_DATA_DIR, "sample_input.json")

_SAFETY_COLOURS = {
    "Organic": "#27ae60",
    "Low-hazard Chemical": "#2980b9",
    "High-hazard Chemical": "#e67e22",
    "Refer to agronomist": "#c0392b",
}


def _run_case(case: dict) -> AgentState:
    orchestrator = CropDiseaseOrchestrator()
    state = AgentState(
        case_id=case["case_id"],
        raw_input=case["raw_input"],
        image_base64=case.get("image_base64"),
        metadata={"crop": case.get("crop", "Unknown")},
    )
    return orchestrator.run(state)


def _generate_html(states: list[AgentState]) -> str:
    rows = []
    for state in states:
        plan = state.treatment_plan
        eval_res = state.evaluation_result
        safety_class = plan.pesticide_safety_class if plan else "Unknown"
        colour = _SAFETY_COLOURS.get(safety_class, "#555")

        top_disease = plan.top_diseases[0].disease_name if plan and plan.top_diseases else "N/A"
        steps = "<br>".join(plan.treatment_steps) if plan else "N/A"
        score = eval_res.score if eval_res else "N/A"
        passed_text = "PASS" if state.passed else "FAIL"
        passed_colour = "#27ae60" if state.passed else "#c0392b"
        disclaimer = plan.disclaimer if plan else ""
        cost = plan.cost_estimate if plan else "N/A"

        rows.append(
            f"<tr>"
            f"<td><b>{state.case_id}</b></td>"
            f"<td>{plan.crop if plan else 'N/A'}</td>"
            f"<td>{top_disease}</td>"
            f"<td style='color:{colour};font-weight:bold'>{safety_class}</td>"
            f"<td>{steps}</td>"
            f"<td>{cost}</td>"
            f"<td>{score}/100</td>"
            f"<td style='color:{passed_colour};font-weight:bold'>{passed_text}</td>"
            f"<td style='font-size:0.8em'>{disclaimer}</td>"
            f"</tr>"
        )

    rows_html = "\n".join(rows)
    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset='utf-8'>
<title>Crop Disease Advisory — Evaluation Report</title>
<style>
  body {{ font-family: Arial, sans-serif; margin: 40px; background: #f9f9f9; }}
  h1 {{ color: #2c6e1f; }}
  table {{ border-collapse: collapse; width: 100%; background: white; }}
  th {{ background: #2c6e1f; color: white; padding: 10px; text-align: left; }}
  td {{ padding: 10px; border-bottom: 1px solid #ddd; vertical-align: top; }}
  tr:hover {{ background: #f1f1f1; }}
</style>
</head>
<body>
<h1>Multi-Agent Crop Disease Detection and Advisory System</h1>
<p>Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
<table>
<tr>
  <th>Case ID</th>
  <th>Crop</th>
  <th>Top Disease</th>
  <th>Safety Class</th>
  <th>Treatment Steps</th>
  <th>Cost Estimate</th>
  <th>Eval Score</th>
  <th>Result</th>
  <th>Disclaimer</th>
</tr>
{rows_html}
</table>
</body>
</html>"""


def run_pipeline() -> list[AgentState]:
    with open(_SAMPLE_INPUT, encoding="utf-8") as f:
        cases = json.load(f)

    futures: list[Future] = []
    with ThreadPoolExecutor(max_workers=len(cases)) as executor:
        for case in cases:
            futures.append(executor.submit(_run_case, case))

    states = [f.result() for f in futures]

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = os.path.join(_DATA_DIR, f"report_{timestamp}.json")
    html_path = os.path.join(_DATA_DIR, f"report_{timestamp}.html")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump([s.model_dump() for s in states], f, indent=2, default=str)

    html_content = _generate_html(states)
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html_content)

    webbrowser.open(f"file:///{html_path.replace(os.sep, '/')}")

    return states
