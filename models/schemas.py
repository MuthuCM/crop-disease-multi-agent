from __future__ import annotations
from typing import Any
from pydantic import BaseModel, Field


class AgentMessage(BaseModel):
    agent: str
    content: str


class DiseaseCandidate(BaseModel):
    disease_name: str
    confidence: str  # high | medium | low
    supporting_evidence: str
    source: str


class TreatmentPlan(BaseModel):
    crop: str
    disease_summary: str
    top_diseases: list[DiseaseCandidate]
    treatment_steps: list[str]
    pesticide_safety_class: str
    cost_estimate: str
    disclaimer: str
    agronomist_referral_required: bool


class EvaluationResult(BaseModel):
    passed: bool
    score: int
    feedback: str


class AgentState(BaseModel):
    case_id: str
    raw_input: str
    image_base64: str | None = None
    symptom_summary: str = ""
    top_diseases: list[DiseaseCandidate] = Field(default_factory=list)
    pesticide_safety_class: str = ""
    treatment_plan: TreatmentPlan | None = None
    evaluation_result: EvaluationResult | None = None
    iteration: int = 0
    passed: bool = False
    messages: list[AgentMessage] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    def log(self, agent: str, content: str) -> None:
        self.messages.append(AgentMessage(agent=agent, content=content))
