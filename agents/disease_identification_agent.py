from __future__ import annotations
import json
from agents.base_agents import RAGKnowledgePromptAgent
from models.schemas import AgentState, DiseaseCandidate
from tools.knowledge_base_tool import retrieve

_SYSTEM = (
    "You are a plant pathologist specialising in Indian crop diseases. "
    "Using the retrieved knowledge base entries, identify the top three probable diseases "
    "matching the symptom summary. For each disease, cite the knowledge base source ID. "
    "Return JSON only: "
    "[{\"disease_name\": str, \"confidence\": str, \"supporting_evidence\": str, \"source\": str}] "
    "where confidence is one of: high, medium, low."
)


class DiseaseIdentificationAgent(RAGKnowledgePromptAgent):
    def __init__(self) -> None:
        super().__init__(_SYSTEM)

    def retrieve(self, query: str) -> str:
        chunks = retrieve(query, n_results=4)
        parts = []
        for chunk in chunks:
            parts.append(f"[{chunk['source']}]\nCrop: {chunk['crop']} | Disease: {chunk['disease']}\n{chunk['content']}")
        return "\n\n".join(parts)

    def run(self, state: AgentState) -> AgentState:
        raw = super().run(state.symptom_summary or state.raw_input)
        try:
            start = raw.find("[")
            end = raw.rfind("]") + 1
            parsed = json.loads(raw[start:end])
            state.top_diseases = [DiseaseCandidate(**item) for item in parsed]
        except Exception:
            state.top_diseases = [
                DiseaseCandidate(
                    disease_name="Unable to parse",
                    confidence="low",
                    supporting_evidence=raw,
                    source="LLM response",
                )
            ]
        state.log("DiseaseIdentificationAgent", raw)
        return state
