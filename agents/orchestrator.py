from __future__ import annotations
from agents.base_agents import MultiAgentOrchestrator
from agents.symptom_analysis_agent import SymptomAnalysisAgent
from agents.disease_identification_agent import DiseaseIdentificationAgent
from agents.pesticide_safety_routing_agent import PesticideSafetyRoutingAgent
from agents.treatment_recommendation_agent import TreatmentRecommendationAgent
from agents.recommendation_evaluation_agent import RecommendationEvaluationAgent
from models.schemas import AgentState

_MAX_ITERATIONS = 3


class CropDiseaseOrchestrator(MultiAgentOrchestrator):
    """
    Orchestrator-Workers + Multi-Agent RAG pattern.

    Sequence:
      1. SymptomAnalysisAgent       — populates symptom_summary (text + optional image)
      2. DiseaseIdentificationAgent — populates top_diseases (RAG over ChromaDB)
      3. PesticideSafetyRoutingAgent — populates pesticide_safety_class
      4. TreatmentRecommendationAgent — populates treatment_plan
      5. RecommendationEvaluationAgent — validates treatment_plan (loop up to _MAX_ITERATIONS)
         If not passed, TreatmentRecommendationAgent reruns with evaluator feedback.
    """

    def __init__(self) -> None:
        super().__init__()
        self.register_agent("symptom", SymptomAnalysisAgent())
        self.register_agent("disease", DiseaseIdentificationAgent())
        self.register_agent("routing", PesticideSafetyRoutingAgent())
        self.register_agent("treatment", TreatmentRecommendationAgent())
        self.register_agent("evaluation", RecommendationEvaluationAgent())

    def run(self, state: AgentState) -> AgentState:
        state = self._agents["symptom"].run(state)
        state = self._agents["disease"].run(state)
        state = self._agents["routing"].run(state)

        for _ in range(_MAX_ITERATIONS):
            state = self._agents["treatment"].run(state)
            state = self._agents["evaluation"].run(state)
            if state.passed:
                break

            if state.evaluation_result:
                state.metadata["evaluator_feedback"] = state.evaluation_result.feedback

        return state
