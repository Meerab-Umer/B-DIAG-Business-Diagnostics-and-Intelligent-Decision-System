"""Shared AnalysisContext and execution log model for B-DIAG multi-agent orchestration."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from agents.base_agent import AgentResult
from analysis.preprocessing import CleaningReport


@dataclass
class AnalysisContext:
    """Shared structured state passed across all seven B-DIAG agents."""

    dataset_name: str
    raw_df: pd.DataFrame
    cleaned_df: pd.DataFrame
    column_mapping: dict[str, str | None]
    business_domain: str = "Retail Business"
    is_synthetic_demo: bool = False
    cleaning_report: CleaningReport | None = None

    # Populated incrementally during workflow execution
    featured_df: pd.DataFrame | None = None
    eda_results: dict[str, Any] = field(default_factory=dict)
    feature_info: dict[str, Any] = field(default_factory=dict)
    historical_results: dict[str, Any] = field(default_factory=dict)
    market_trends_results: dict[str, Any] = field(default_factory=dict)
    ml_results: dict[str, Any] = field(default_factory=dict)
    anomaly_results: dict[str, Any] = field(default_factory=dict)
    detected_problems: list[dict[str, Any]] = field(default_factory=list)
    root_causes: dict[str, Any] = field(default_factory=dict)
    customer_needs_results: dict[str, Any] = field(default_factory=dict)
    strategies: list[dict[str, Any]] = field(default_factory=list)
    evaluated_strategies: list[dict[str, Any]] = field(default_factory=list)
    market_action_priorities: list[dict[str, Any]] = field(default_factory=list)
    recommended_strategy: dict[str, Any] | None = None
    verification_results: dict[str, Any] = field(default_factory=dict)

    # Agent results & orchestration logs
    agent_results: dict[str, AgentResult] = field(default_factory=dict)
    execution_logs: list[dict[str, Any]] = field(default_factory=list)
    agent_statuses: dict[str, str] = field(
        default_factory=lambda: {
            "DataAnalystAgent": "pending",
            "MLEngine": "pending",
            "ProblemDetectorAgent": "pending",
            "RootCauseAgent": "pending",
            "CustomerNeedsAgent": "pending",
            "StrategyAgent": "pending",
            "DecisionEvaluatorAgent": "pending",
            "VerificationAgent": "pending",
        }
    )

    def log_event(self, step: str, status: str, message: str) -> None:
        """Append a timestamped orchestration event."""
        self.execution_logs.append(
            {
                "timestamp": datetime.now(timezone.utc).strftime("%H:%M:%S"),
                "step": step,
                "status": status,
                "message": message,
            }
        )
