from __future__ import annotations
from agents.base_agents import AugmentedPromptAgent, _chat
from models.schemas import AgentState

_SYSTEM = (
    "You are an expert agronomist with 20 years of field experience across India. "
    "Your role is to carefully analyse a farmer's description of crop symptoms (and optionally "
    "an uploaded crop image) and extract a structured symptom summary. "
    "Identify: affected crop part, symptom pattern, colour changes, lesion shape, spread pattern, "
    "environmental conditions, and crop growth stage. "
    "Be precise and use agronomic terminology. Do not diagnose — only summarise observations."
)


class SymptomAnalysisAgent(AugmentedPromptAgent):
    def __init__(self) -> None:
        super().__init__(_SYSTEM)

    def run(self, state: AgentState) -> AgentState:
        prompt = (
            f"Case ID: {state.case_id}\n"
            f"Crop: {state.metadata.get('crop', 'Unknown')}\n\n"
            f"Farmer's description:\n{state.raw_input}\n\n"
            "Produce a structured symptom summary with sections: "
            "Affected Parts, Symptom Pattern, Colour/Texture Changes, "
            "Spread and Severity, Environmental Conditions, Growth Stage."
        )

        if state.image_base64:
            messages = [
                {"role": "system", "content": _SYSTEM},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{state.image_base64}",
                                "detail": "high",
                            },
                        },
                    ],
                },
            ]
            summary = _chat(messages)
        else:
            summary = super().run(prompt)

        state.symptom_summary = summary
        state.log("SymptomAnalysisAgent", summary)
        return state
