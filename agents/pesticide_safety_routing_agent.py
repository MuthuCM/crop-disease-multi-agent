from __future__ import annotations
from agents.base_agents import RoutingAgent
from models.schemas import AgentState

_ROUTES = ["Organic", "Low-hazard Chemical", "High-hazard Chemical", "Refer to agronomist"]

_SYSTEM = (
    "You are a pesticide safety officer at a Krishi Vigyan Kendra. "
    "Based on the identified diseases and treatment context, classify the safety level "
    "of the recommended treatment. "
    "Rules: "
    "- 'Organic': treatment uses only biocontrol agents, botanicals (neem), or nutrient amendments. "
    "- 'Low-hazard Chemical': recommended chemicals are WHO Class III or U (e.g., mancozeb, copper oxychloride, imidacloprid at label dose). "
    "- 'High-hazard Chemical': recommended chemicals include WHO Class I or II products, or combination of multiple synthetic pesticides. "
    "- 'Refer to agronomist': disease is unidentified, quarantine pest involved, or multiple severe diseases present. "
    "Return only the route name — no explanation."
)


class PesticideSafetyRoutingAgent(RoutingAgent):
    def __init__(self) -> None:
        super().__init__(_ROUTES, _SYSTEM)

    def run(self, state: AgentState) -> AgentState:
        diseases_text = "\n".join(
            f"- {d.disease_name} (confidence: {d.confidence}, source: {d.source})"
            for d in state.top_diseases
        )
        input_text = (
            f"Crop: {state.metadata.get('crop', 'Unknown')}\n"
            f"Symptom summary: {state.symptom_summary[:300]}\n\n"
            f"Top disease candidates:\n{diseases_text}"
        )
        result = self.route(input_text)
        matched = next((r for r in _ROUTES if r.lower() in result.lower()), "Low-hazard Chemical")
        state.pesticide_safety_class = matched
        state.log("PesticideSafetyRoutingAgent", f"Safety classification: {matched}")
        return state
