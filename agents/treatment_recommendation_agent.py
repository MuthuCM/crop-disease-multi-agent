from __future__ import annotations
import json as _json
from agents.base_agents import KnowledgeAugmentedPromptAgent
from models.schemas import AgentState, TreatmentPlan, DiseaseCandidate

_TREATMENT_KNOWLEDGE = """
TREATMENT PROTOCOL PRINCIPLES FOR INDIAN FARMERS:

Organic / Low-input treatments (preferred where available):
- Neem-based products: NSKE 5%, neem oil 3% — safe, biodegradable, effective for many pests/fungi
- Biocontrol agents: Trichoderma viride, Beauveria bassiana, Bacillus subtilis, NPV — no MRL concerns
- Copper-based fungicides: copper oxychloride, copper hydroxide — broad-spectrum, low mammalian toxicity
- Nutrient deficiencies: always verify with soil test before applying fertilizers

Chemical treatment guidelines:
- Always apply at recommended dose — do not exceed
- Observe pre-harvest interval (PHI) strictly
- Rotate chemical groups to prevent resistance
- Wear PPE: gloves, mask, goggles when applying any chemical

Safety thresholds:
- If the primary recommendation involves WHO Class I or II pesticides (e.g., monocrotophos, endosulfan, chlorpyrifos at high dose), classify as High-hazard
- Systemic insecticides for vector management (imidacloprid, thiamethoxam): Low-hazard at recommended doses
- Biocontrol and botanical: Organic
- Quarantine pests or unidentified disease: Refer to agronomist

Mandatory disclaimer for all recommendations:
"These recommendations are AI-generated advisory guidance only. Final decisions must be validated by a certified agronomist or the local Krishi Vigyan Kendra (KVK). Do not apply pesticides without reading the label."

Cost-awareness:
- Provide cost estimates in INR per acre
- Prefer lower-cost organic options where efficacy is comparable
"""

_SYSTEM = (
    "You are an agricultural extension officer specialising in crop protection for Indian smallholder farmers. "
    "Using the treatment protocol knowledge provided, generate a practical, cost-aware treatment plan. "
    "Return JSON only matching this schema: "
    "{\"crop\": str, \"disease_summary\": str, \"top_diseases\": [{\"disease_name\": str, \"confidence\": str, "
    "\"supporting_evidence\": str, \"source\": str}], \"treatment_steps\": [str], "
    "\"pesticide_safety_class\": str, \"cost_estimate\": str, \"disclaimer\": str, "
    "\"agronomist_referral_required\": bool}"
)


class TreatmentRecommendationAgent(KnowledgeAugmentedPromptAgent):
    def __init__(self) -> None:
        super().__init__(_SYSTEM, _TREATMENT_KNOWLEDGE)

    def run(self, state: AgentState) -> AgentState:
        diseases_json = _json.dumps(
            [d.model_dump() for d in state.top_diseases], indent=2
        )
        crop = state.metadata.get("crop", "Unknown")
        feedback = state.metadata.get("evaluator_feedback", "")
        feedback_section = f"\nEvaluator feedback to address:\n{feedback}\n" if feedback else ""
        prompt = (
            f"Case ID: {state.case_id}\n"
            f"Crop: {crop}\n\n"
            f"Symptom summary:\n{state.symptom_summary}\n\n"
            f"Top disease candidates:\n{diseases_json}\n"
            f"Safety class from routing: {state.pesticide_safety_class}\n"
            f"{feedback_section}\n"
            "Generate the treatment plan JSON."
        )
        raw = super().run(prompt)
        try:
            start = raw.find("{")
            end = raw.rfind("}") + 1
            parsed = _json.loads(raw[start:end])
            parsed["top_diseases"] = [d.model_dump() for d in state.top_diseases]
            state.treatment_plan = TreatmentPlan(**parsed)
        except Exception:
            safety_class = state.pesticide_safety_class or "Low-hazard Chemical"
            state.treatment_plan = TreatmentPlan(
                crop=crop,
                disease_summary=state.symptom_summary[:200],
                top_diseases=state.top_diseases,
                treatment_steps=["Consult a certified agronomist for diagnosis and treatment."],
                pesticide_safety_class=safety_class,
                cost_estimate="Varies — consult local KVK",
                disclaimer=(
                    "These recommendations are AI-generated advisory guidance only. "
                    "Final decisions must be validated by a certified agronomist or the local "
                    "Krishi Vigyan Kendra (KVK). Do not apply pesticides without reading the label."
                ),
                agronomist_referral_required=True,
            )
        state.log("TreatmentRecommendationAgent", raw)
        return state
