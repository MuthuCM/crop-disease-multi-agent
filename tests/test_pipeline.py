from __future__ import annotations
import json
import unittest
from unittest.mock import patch, MagicMock


_SYMPTOM_RESPONSE = (
    "Affected Parts: Leaves, stem neck. "
    "Symptom Pattern: Diamond-shaped lesions with grey centres and brown margins. "
    "Colour/Texture Changes: Grey-brown necrotic tissue. "
    "Spread and Severity: Widespread across canopy, moderate-to-severe. "
    "Environmental Conditions: High humidity, 27°C. "
    "Growth Stage: Flowering."
)

_DISEASE_RESPONSE = json.dumps([
    {
        "disease_name": "Rice Blast",
        "confidence": "high",
        "supporting_evidence": "Diamond-shaped lesions with grey centre on leaves and neck rot typical of Magnaporthe oryzae",
        "source": "ICAR Rice Disease Management Guidelines 2023",
    },
    {
        "disease_name": "Brown Spot",
        "confidence": "medium",
        "supporting_evidence": "Brown lesions on leaves under humid conditions",
        "source": "IRRI Disease Bulletin",
    },
    {
        "disease_name": "Sheath Blight",
        "confidence": "low",
        "supporting_evidence": "Lesions present but pattern differs",
        "source": "NIPHM Guidelines",
    },
])

_ROUTING_RESPONSE = "Low-hazard Chemical"

_TREATMENT_RESPONSE = json.dumps({
    "crop": "Rice",
    "disease_summary": "Rice Blast infection showing classic diamond-shaped lesions with grey centres and brown margins on leaves with neck rot symptoms during flowering stage under high humidity conditions.",
    "top_diseases": [],
    "treatment_steps": [
        "Apply tricyclazole 75% WP at 0.6 g/L immediately.",
        "Repeat spray after 10 days if conditions remain humid.",
        "Avoid excess nitrogen fertilization.",
        "Drain field to reduce humidity around plants.",
        "Monitor daily and consult KVK if no improvement in 7 days.",
    ],
    "pesticide_safety_class": "Low-hazard Chemical",
    "cost_estimate": "INR 800-1200 per acre",
    "disclaimer": (
        "These recommendations are AI-generated advisory guidance only. "
        "Final decisions must be validated by a certified agronomist or the local "
        "Krishi Vigyan Kendra (KVK). Do not apply pesticides without reading the label."
    ),
    "agronomist_referral_required": True,
})

_EVAL_RESPONSE = json.dumps({"passed": True, "score": 91, "feedback": "All criteria met. Clear disease summary, three treatment steps, valid safety class, INR cost estimate, and KVK disclaimer present."})


class TestPipelineIntegration(unittest.TestCase):
    def _run_state(self, responses: list[str]):
        from models.schemas import AgentState
        from agents.orchestrator import CropDiseaseOrchestrator

        call_count = 0

        def side_effect(**kwargs):
            nonlocal call_count
            text = responses[min(call_count, len(responses) - 1)]
            call_count += 1
            mock_choice = MagicMock()
            mock_choice.message.content = text
            mock_response = MagicMock()
            mock_response.choices = [mock_choice]
            return mock_response

        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = side_effect

        with patch("agents.base_agents._client", mock_client):
            with patch("tools.knowledge_base_tool.retrieve") as mock_retrieve:
                mock_retrieve.return_value = [
                    {
                        "source": "ICAR Rice Disease Management Guidelines 2023",
                        "crop": "Rice",
                        "disease": "Rice Blast",
                        "type": "fungal",
                        "content": "Rice Blast causes diamond-shaped lesions with grey centres...",
                    }
                ]
                state = AgentState(
                    case_id="TEST001",
                    raw_input="Diamond-shaped brown spots on rice leaves with grey centres.",
                    metadata={"crop": "Rice"},
                )
                orchestrator = CropDiseaseOrchestrator()
                return orchestrator.run(state)

    def _responses(self) -> list[str]:
        return [
            _SYMPTOM_RESPONSE,
            _DISEASE_RESPONSE,
            _ROUTING_RESPONSE,
            _TREATMENT_RESPONSE,
            _EVAL_RESPONSE,
        ]

    def test_full_pipeline_runs(self):
        state = self._run_state(self._responses())
        self.assertIsNotNone(state)
        self.assertNotEqual(state.symptom_summary, "")

    def test_agent_state_populated(self):
        state = self._run_state(self._responses())
        self.assertNotEqual(state.symptom_summary, "")
        self.assertGreater(len(state.top_diseases), 0)
        self.assertIsNotNone(state.treatment_plan)
        self.assertIsNotNone(state.evaluation_result)

    def test_pesticide_safety_class_set(self):
        state = self._run_state(self._responses())
        self.assertNotEqual(state.pesticide_safety_class, "")

    def test_evaluation_loop_terminates(self):
        state = self._run_state(self._responses())
        self.assertLessEqual(state.iteration, 3)

    def test_passed_on_good_plan(self):
        state = self._run_state(self._responses())
        self.assertTrue(state.passed)

    def test_message_log_has_entries(self):
        state = self._run_state(self._responses())
        self.assertGreater(len(state.messages), 0)

    def test_treatment_plan_has_disclaimer(self):
        state = self._run_state(self._responses())
        self.assertIsNotNone(state.treatment_plan)
        self.assertIn("agronomist", state.treatment_plan.disclaimer.lower())

    def test_top_diseases_have_source(self):
        state = self._run_state(self._responses())
        self.assertGreater(len(state.top_diseases), 0)
        self.assertNotEqual(state.top_diseases[0].source, "")


if __name__ == "__main__":
    unittest.main()
