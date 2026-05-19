from __future__ import annotations
import os
from typing import Any
from dotenv import load_dotenv
from openai import OpenAI
from tenacity import retry, wait_random_exponential, stop_after_attempt

load_dotenv()

_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY", ""))
_MODEL = "gpt-4o"


def _chat(messages: list[dict], **kwargs: Any) -> str:
    @retry(wait=wait_random_exponential(min=1, max=20), stop=stop_after_attempt(3))
    def _call() -> str:
        response = _client.chat.completions.create(
            model=_MODEL, messages=messages, **kwargs
        )
        return response.choices[0].message.content or ""

    return _call()


class DirectPromptAgent:
    """Sends a raw prompt to the LLM and returns the response."""

    def run(self, prompt: str) -> str:
        return _chat([{"role": "user", "content": prompt}])


class AugmentedPromptAgent:
    """Injects a system persona before the user prompt."""

    def __init__(self, system_prompt: str) -> None:
        self.system_prompt = system_prompt

    def run(self, prompt: str) -> str:
        return _chat(
            [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": prompt},
            ]
        )


class KnowledgeAugmentedPromptAgent:
    """Augments the prompt with static domain knowledge."""

    def __init__(self, system_prompt: str, knowledge: str) -> None:
        self.system_prompt = system_prompt
        self.knowledge = knowledge

    def run(self, prompt: str) -> str:
        augmented = f"KNOWLEDGE BASE:\n{self.knowledge}\n\nUSER REQUEST:\n{prompt}"
        return _chat(
            [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": augmented},
            ]
        )


class RAGKnowledgePromptAgent:
    """Retrieves relevant context then augments the prompt."""

    def __init__(self, system_prompt: str) -> None:
        self.system_prompt = system_prompt

    def retrieve(self, query: str) -> str:
        raise NotImplementedError("Subclasses must implement retrieve()")

    def run(self, query: str) -> str:
        context = self.retrieve(query)
        augmented = f"RETRIEVED CONTEXT:\n{context}\n\nQUERY:\n{query}"
        return _chat(
            [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": augmented},
            ]
        )


class EvaluationAgent:
    """Validates output against a rubric. Returns pass/fail + feedback."""

    def __init__(self, rubric: str) -> None:
        self.rubric = rubric

    def evaluate(self, content: str) -> str:
        prompt = (
            f"EVALUATION RUBRIC:\n{self.rubric}\n\n"
            f"CONTENT TO EVALUATE:\n{content}\n\n"
            "Respond with JSON: {\"passed\": bool, \"score\": int (0-100), \"feedback\": str}"
        )
        return _chat([{"role": "user", "content": prompt}])


class RoutingAgent:
    """Classifies input and returns a routing decision."""

    def __init__(self, routes: list[str], system_prompt: str) -> None:
        self.routes = routes
        self.system_prompt = system_prompt

    def route(self, input_text: str) -> str:
        routes_str = ", ".join(self.routes)
        prompt = (
            f"Available routes: {routes_str}\n\n"
            f"Input: {input_text}\n\n"
            f"Return only the route name that best matches."
        )
        return _chat(
            [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": prompt},
            ]
        ).strip()


class ActionPlanningAgent:
    """Decomposes a high-level goal into ordered sub-tasks."""

    def __init__(self, system_prompt: str) -> None:
        self.system_prompt = system_prompt

    def plan(self, goal: str) -> list[str]:
        prompt = (
            f"Goal: {goal}\n\n"
            "Return a numbered list of concrete sub-tasks to accomplish this goal."
        )
        response = _chat(
            [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": prompt},
            ]
        )
        lines = [ln.strip() for ln in response.splitlines() if ln.strip()]
        return [ln for ln in lines if ln]


class MultiAgentOrchestrator:
    """
    Base orchestrator that holds shared AgentState and routes to registered workers.
    Subclasses implement the domain-specific multi-agent pattern.
    """

    def __init__(self) -> None:
        self._agents: dict[str, Any] = {}

    def register_agent(self, name: str, agent: Any) -> None:
        self._agents[name] = agent

    def route(self, name: str, *args: Any, **kwargs: Any) -> Any:
        if name not in self._agents:
            raise KeyError(f"Agent '{name}' is not registered.")
        return self._agents[name].run(*args, **kwargs)

    def run(self, state: Any) -> Any:
        raise NotImplementedError("Subclasses must implement run(state)")
