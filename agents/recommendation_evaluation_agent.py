from __future__ import annotations
import json as _json
from agents.base_agents import EvaluationAgent
from models.schemas import AgentState, EvaluationResult

_RUBRIC = """
Evaluate the crop disease treatment plan against ALL of the following criteria:
1. crop field is non-empty and matches the farmer's stated crop (10 pts)
2. disease_summary clearly describes the condition in ≥20 words (15 pts)
3. top_diseases contains at least one entry with source citation (15 pts)
4. treatment_steps contains at least three actionable steps (20 pts)
5. pesticide_safety_class is one of: Organic, Low-hazard Chemical, High-hazard Chemical, Refer to agronomist (15 pts)
6. cost_estimate is non-empty and in INR (10 pts)
7. disclaimer field is non-empty and mentions agronomist or KVK review (10 pts)
8. agronomist_referral_required is present (5 pts)

Score out of 100. passed = true if score >= 80.
Return JSON only: {"passed": bool, "score": int, "feedback": str}
"""


class RecommendationEvaluationAgent(EvaluationAgent):
    def __init__(self) -> None:
        super().__init__(_RUBRIC)

    def run(self, state: AgentState) -> AgentState:
        if state.treatment_plan is None:
            state.evaluation_result = EvaluationResult(
                passed=False, score=0, feedback="No treatment plan generated."
            )
            state.passed = False
            return state

        raw = self.evaluate(state.treatment_plan.model_dump_json(indent=2))
        try:
            start = raw.find("{")
            end = raw.rfind("}") + 1
            parsed = _json.loads(raw[start:end])
            result = EvaluationResult(**parsed)
        except Exception:
            result = EvaluationResult(passed=False, score=0, feedback=raw)

        state.evaluation_result = result
        state.passed = result.passed
        state.iteration += 1
        state.log(
            "RecommendationEvaluationAgent",
            f"Iteration {state.iteration}: score={result.score}, passed={result.passed}, feedback={result.feedback}",
        )
        return state
