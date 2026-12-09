"""LLM provider manager with automatic deterministic Python fallback and future extension hook."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from llm.ollama_provider import OllamaProvider, OllamaStatus
from utils.helpers import safe_json_dumps


class BaseReasoningProvider(ABC):
    """Abstract interface for reasoning providers (Python fallback, Ollama, or future external)."""

    @property
    @abstractmethod
    def mode_name(self) -> str:
        """Human-readable reasoning mode identifier."""

    @abstractmethod
    def synthesize(
        self,
        agent_role: str,
        verified_facts: dict[str, Any],
        fallback_narrative: str,
    ) -> dict[str, Any]:
        """Generate grounded natural-language reasoning from verified Python facts."""


class PythonFallbackProvider(BaseReasoningProvider):
    """100% deterministic, offline Python reasoning engine requiring zero LLM dependencies."""

    @property
    def mode_name(self) -> str:
        return "Python Deterministic Reasoning"

    def synthesize(
        self,
        agent_role: str,
        verified_facts: dict[str, Any],
        fallback_narrative: str,
    ) -> dict[str, Any]:
        return {
            "mode": self.mode_name,
            "model": "rule-based-statistical-engine",
            "narrative": fallback_narrative,
            "used_llm": False,
        }


class OllamaReasoningProvider(BaseReasoningProvider):
    """Local open-source LLM reasoning grounded strictly on Python-verified metrics."""

    def __init__(self, ollama: OllamaProvider, model_name: str) -> None:
        self.ollama = ollama
        self.model_name = model_name

    @property
    def mode_name(self) -> str:
        return f"Local Ollama ({self.model_name})"

    def synthesize(
        self,
        agent_role: str,
        verified_facts: dict[str, Any],
        fallback_narrative: str,
    ) -> dict[str, Any]:
        facts_json = safe_json_dumps(verified_facts, indent=2)
        if len(facts_json) > 3500:
            facts_json = facts_json[:3500] + "\n... (truncated)"

        prompt = (
            f"You are the {agent_role} in the B-DIAG multi-agent business diagnostics system.\n"
            f"Write a concise, executive 3-5 sentence analytical explanation grounded strictly in these verified Python calculations:\n"
            f"```json\n{facts_json}\n```\n"
            f"Baseline deterministic summary for reference:\n{fallback_narrative}\n"
            "Do not invent any new numbers or percentages."
        )
        try:
            text = self.ollama.generate_text(
                model=self.model_name,
                prompt=prompt,
                system_prompt="You are a precise quantitative business analyst.",
            )
            if text:
                return {
                    "mode": self.mode_name,
                    "model": self.model_name,
                    "narrative": text,
                    "used_llm": True,
                }
        except Exception as exc:
            return {
                "mode": "Python Deterministic Reasoning (Ollama Fallback)",
                "model": "rule-based-statistical-engine",
                "narrative": fallback_narrative,
                "used_llm": False,
                "llm_warning": f"Ollama error ({exc}); reverted safely to Python reasoning.",
            }

        return {
            "mode": "Python Deterministic Reasoning",
            "model": "rule-based-statistical-engine",
            "narrative": fallback_narrative,
            "used_llm": False,
        }


class FutureExternalProviderStub(BaseReasoningProvider):
    """Architectural extension hook for optional future external APIs (disabled by default)."""

    @property
    def mode_name(self) -> str:
        return "External Provider Stub (Disabled)"

    def synthesize(
        self,
        agent_role: str,
        verified_facts: dict[str, Any],
        fallback_narrative: str,
    ) -> dict[str, Any]:
        raise NotImplementedError(
            "External paid providers are intentionally disabled in B-DIAG's free core architecture."
        )


class ProviderManager:
    """Selects and manages active reasoning provider (Ollama or Python fallback)."""

    def __init__(self, base_url: str | None = None) -> None:
        self.ollama = OllamaProvider(base_url=base_url)

    def get_ollama_status(self) -> OllamaStatus:
        """Inspect local Ollama server and installed open-source models."""
        return self.ollama.check_availability()

    def get_provider(
        self,
        use_ollama: bool = False,
        selected_model: str | None = None,
    ) -> BaseReasoningProvider:
        """Return OllamaReasoningProvider when requested & available, else PythonFallbackProvider."""
        if not use_ollama or not selected_model:
            return PythonFallbackProvider()

        status = self.ollama.check_availability()
        if status.available and selected_model in status.installed_models:
            return OllamaReasoningProvider(self.ollama, selected_model)
        return PythonFallbackProvider()
