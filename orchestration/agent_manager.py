"""Multi-agent orchestration manager connecting all 6 agents, ML engine, LLM provider, and SQLite."""

from __future__ import annotations

from typing import Any, Callable

import pandas as pd

from agents.data_analyst import DataAnalystAgent
from agents.customer_needs import CustomerNeedsAgent
from agents.decision_evaluator import DecisionEvaluatorAgent
from agents.problem_detector import ProblemDetectorAgent
from agents.root_cause import RootCauseAgent
from agents.strategy import StrategyAgent
from agents.verification import VerificationAgent
from analysis.preprocessing import CleaningReport
from analysis.market_trends import analyze_market_trends
from database.db_manager import DatabaseManager
from llm.provider_manager import ProviderManager
from models.classification import run_classification_suite
from models.clustering import run_clustering_suite
from models.forecasting import run_forecasting_suite
from models.regression import run_regression_suite
from orchestration.workflow import AnalysisContext


class AgentManager:
    """Coordinates sequential execution of the 7 B-DIAG agents and ML pipeline."""

    def __init__(self, db_manager: DatabaseManager | None = None) -> None:
        self.db = db_manager
        self.provider_manager = ProviderManager()
        self.agents = [
            DataAnalystAgent(),
            ProblemDetectorAgent(),
            RootCauseAgent(),
            CustomerNeedsAgent(),
            StrategyAgent(),
            DecisionEvaluatorAgent(),
            VerificationAgent(),
]

    def _run_ml_pipeline(self, context: AnalysisContext) -> dict[str, Any]:
        """Run Regression, Classification, Clustering, and Forecasting with leakage prevention."""
        df = context.featured_df if context.featured_df is not None else context.cleaned_df
        mapping = context.column_mapping
        monthly = context.historical_results.get("monthly_series", [])

        regression = run_regression_suite(df, mapping, target_role="revenue")
        classification = run_classification_suite(df, mapping)
        clustering = run_clustering_suite(df, mapping)
        forecasting = run_forecasting_suite(monthly, metric="revenue", horizon=4)

        return {
            "regression": regression,
            "classification": classification,
            "clustering": clustering,
            "forecasting": forecasting,
        }

    def run_full_diagnostics(
        self,
        dataset_name: str,
        raw_df: pd.DataFrame,
        cleaned_df: pd.DataFrame,
        column_mapping: dict[str, str | None],
        business_domain: str = "Retail Business",
        cleaning_report: CleaningReport | None = None,
        is_synthetic_demo: bool = False,
        use_ollama: bool = False,
        ollama_model: str | None = None,
        progress_callback: Callable[[str, str], None] | None = None,
    ) -> AnalysisContext:
        """Execute end-to-end multi-agent diagnostic workflow and persist summary to SQLite."""
        context = AnalysisContext(
            dataset_name=dataset_name,
            raw_df=raw_df,
            cleaned_df=cleaned_df,
            column_mapping=column_mapping,
            business_domain=business_domain,
            is_synthetic_demo=is_synthetic_demo,
            cleaning_report=cleaning_report,
        )

        provider = self.provider_manager.get_provider(
            use_ollama=use_ollama, selected_model=ollama_model
        )
        context.log_event("Orchestrator", "started", f"Diagnostic workflow initialized ({provider.mode_name}).")

        run_id: int | None = None
        if self.db is not None:
            try:
                ds_id = self.db.save_dataset_record(
                    name=dataset_name,
                    filename=dataset_name,
                    rows=len(raw_df),
                    cols=raw_df.shape[1],
                    quality_score=cleaning_report.quality_score if cleaning_report else None,
                    column_mapping=column_mapping,
                )
                run_id = self.db.create_analysis_run(
                    dataset_id=ds_id,
                    business_domain=business_domain,
                    llm_provider=provider.mode_name,
                    llm_model=ollama_model if use_ollama else "python-fallback",
                    status="running",
                )
            except Exception as exc:
                context.log_event("Database", "warning", f"SQLite logging skipped: {exc}")

        def _notify(step: str, msg: str) -> None:
            if progress_callback:
                progress_callback(step, msg)

        # Step 1: Agent 1 — Data Analyst
        analyst = self.agents[0]
        context.agent_statuses[analyst.agent_name] = "running"
        _notify(analyst.role_title, "Analyzing schema, EDA, KPIs, and historical periods...")
        res1 = analyst.run(context, provider)
        context.agent_results[analyst.agent_name] = res1
        context.agent_statuses[analyst.agent_name] = res1.status
        context.log_event(analyst.agent_name, res1.status, res1.summary)

        # Step 2: Market Trends & Business Growth Intelligence
        _notify(
            "Market Trends Intelligence",
            "Analyzing business trends, growth opportunities, and weaknesses..."
        )
        try:
            context.market_trends_results = analyze_market_trends(
                context.historical_results
            )
            context.log_event(
                "MarketTrends",
                "completed",
                "Market trends and business improvement analysis completed."
            )
        except Exception as exc:
            context.market_trends_results = {
                "available": False,
                "reason": str(exc),
            }
            context.log_event(
                "MarketTrends",
                "failed",
                f"Market trends analysis error: {exc}"
            )



        # Step 2: ML Engine (runs on featured_df before Problem Detector & Verification)
        context.agent_statuses["MLEngine"] = "running"
        _notify("Machine Learning Engine", "Training Regression, Classification, Clustering & Forecasting models...")
        try:
            context.ml_results = self._run_ml_pipeline(context)
            context.agent_statuses["MLEngine"] = "completed"
            context.log_event("MLEngine", "completed", "Completed ML suite across applicable tasks.")
        except Exception as exc:
            context.agent_statuses["MLEngine"] = "failed"
            context.log_event("MLEngine", "failed", f"ML pipeline error: {exc}")

        # Steps 3..7: Agents 2 through 6 in required sequence
        for agent in self.agents[1:]:
            context.agent_statuses[agent.agent_name] = "running"
            _notify(agent.role_title, f"Running {agent.role_title}...")
            res = agent.run(context, provider)
            context.agent_results[agent.agent_name] = res
            context.agent_statuses[agent.agent_name] = res.status
            context.log_event(agent.agent_name, res.status, res.summary)

        # Persist results to SQLite
        if self.db is not None and run_id is not None:
            try:
                for ag_name, ag_res in context.agent_results.items():
                    self.db.save_agent_log(
                        run_id=run_id,
                        agent_name=ag_name,
                        status=ag_res.status,
                        execution_ms=ag_res.execution_ms,
                        summary=ag_res.summary,
                    )
                self.db.save_problems(run_id, context.detected_problems)
                self.db.save_strategies(run_id, context.evaluated_strategies)
                verdict = context.verification_results.get("verdict", "UNKNOWN")
                self.db.update_analysis_run(
                    run_id=run_id,
                    status="completed",
                    verification_status=verdict,
                    summary={
                        "problems_count": len(context.detected_problems),
                        "strategies_count": len(context.evaluated_strategies),
                        "recommended": (context.recommended_strategy or {}).get("title"),
                    },
                )
            except Exception as exc:
                context.log_event("Database", "warning", f"Failed to persist run summary: {exc}")

        context.log_event("Orchestrator", "completed", "All 7 agents and verification completed.")
        _notify("Complete", "Diagnostic workflow complete.")
        return context
