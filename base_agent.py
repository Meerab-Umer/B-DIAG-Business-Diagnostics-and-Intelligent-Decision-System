"""Base class and structured output contract for all six B-DIAG AI agents."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from llm.provider_manager import BaseReasoningProvider, PythonFallbackProvider


@dataclass
class AgentResult:
    """Standardized structured output exchanged between agents and orchestrator."""

    agent_name: str
    role_title: str
    status: str  # "completed" | "failed" | "skipped"
    summary: str
    narrative: str
    reasoning_mode: str
    data: dict[str, Any] = field(default_factory=dict)
    evidence: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    confidence: float = 0.0
    execution_ms: float = 0.0


class BaseAgent(ABC):
    """Abstract base class for independent B-DIAG diagnostic agents."""

    agent_name: str = "BaseAgent"
    role_title: str = "Base Agent"

    def run(
        self,
        context: Any,
        reasoning_provider: BaseReasoningProvider | None = None,
    ) -> AgentResult:
        """Execute agent logic with timing and error boundary."""
        start = time.perf_counter()
        provider = reasoning_provider or PythonFallbackProvider()
        try:
            result = self._execute(context, provider)
            result.execution_ms = round((time.perf_counter() - start) * 1000.0, 2)
            return result
        except Exception as exc:
            elapsed = round((time.perf_counter() - start) * 1000.0, 2)
            return AgentResult(
                agent_name=self.agent_name,
                role_title=self.role_title,
                status="failed",
                summary=f"{self.agent_name} encountered an error: {exc}",
                narrative=f"Execution failed safely: {exc}",
                reasoning_mode=provider.mode_name,
                errors=[str(exc)],
                confidence=0.0,
                execution_ms=elapsed,
            )

    @abstractmethod
    def _execute(self, context: Any, provider: BaseReasoningProvider) -> AgentResult:
        """Implement domain-specific analytical processing."""
