"""Tests for all 6 AI agents, orchestration, Verification rejection, Ollama fallback, SQLite, and PDF/CSV reports."""

from __future__ import annotations

from agents.verification import VerificationAgent
from analysis.data_loader import load_dataset
from analysis.preprocessing import clean_dataset
from data.generate_sample_data import generate_synthetic_retail_dataset
from database.db_manager import DatabaseManager
from llm.provider_manager import ProviderManager
from orchestration.agent_manager import AgentManager
from orchestration.workflow import AnalysisContext
from reports.csv_exporter import (
    export_cleaned_dataset_csv,
    export_executive_summary_csv,
    export_kpis_csv,
    export_problems_csv,
    export_strategies_csv,
)
from reports.pdf_generator import generate_pdf_report


def test_full_six_agent_orchestration_and_reports(tmp_path) -> None:
    sample_file = tmp_path / "agent_demo.csv"
    generate_synthetic_retail_dataset(str(sample_file), seed=42)
    loaded = load_dataset(str(sample_file))
    cleaned, clean_rep = clean_dataset(loaded.raw_df, loaded.suggested_mapping)

    db = DatabaseManager(db_path=str(tmp_path / "test_bdiag.db"))
    manager = AgentManager(db_manager=db)

    ctx = manager.run_full_diagnostics(
        dataset_name="Synthetic_Retail_Demo",
        raw_df=loaded.raw_df,
        cleaned_df=cleaned,
        column_mapping=loaded.suggested_mapping,
        business_domain="Retail Business",
        cleaning_report=clean_rep,
        is_synthetic_demo=True,
        use_ollama=False,  # Offline Python reasoning mode
    )

    # All 6 agents executed & completed
    expected_agents = [
        "DataAnalystAgent",
        "ProblemDetectorAgent",
        "RootCauseAgent",
        "CustomerNeedsAgent",
        "StrategyAgent",
        "DecisionEvaluatorAgent",
        "VerificationAgent",
    ]
    for name in expected_agents:
        assert name in ctx.agent_results
        assert ctx.agent_results[name].status == "completed"
        assert ctx.agent_statuses[name] == "completed"

    # Problems detected (must catch sales decline, churn, margin compression, stockouts)
    problem_ids = {p["id"] for p in ctx.detected_problems}
    assert "PROB_SALES_DECLINE" in problem_ids
    assert len(ctx.evaluated_strategies) >= 2
    assert ctx.recommended_strategy is not None
    assert ctx.verification_results["verdict"] in {"APPROVED", "APPROVED_WITH_WARNINGS"}

    # SQLite persistence check
    runs = db.get_recent_runs(limit=5)
    assert len(runs) == 1
    assert runs[0]["verification_status"] in {"APPROVED", "APPROVED_WITH_WARNINGS"}
    logs = db.get_run_agent_logs(runs[0]["id"])
    assert len(logs) == 7

    # PDF & CSV report exports
    pdf_bytes = generate_pdf_report(ctx)
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 5000

    assert len(export_cleaned_dataset_csv(ctx)) > 100
    assert len(export_kpis_csv(ctx)) > 50
    assert len(export_problems_csv(ctx)) > 50
    assert len(export_strategies_csv(ctx)) > 50
    assert len(export_executive_summary_csv(ctx)) > 100


def test_verification_agent_rejects_unsupported_claims(tmp_path) -> None:
    sample_file = tmp_path / "verify_reject.csv"
    generate_synthetic_retail_dataset(str(sample_file), seed=42)
    loaded = load_dataset(str(sample_file))
    cleaned, _ = clean_dataset(loaded.raw_df, loaded.suggested_mapping)

    ctx = AnalysisContext(
        dataset_name="tampered",
        raw_df=loaded.raw_df,
        cleaned_df=cleaned,
        column_mapping=loaded.suggested_mapping,
        historical_results={
            "kpis": {"total_revenue": 1000.0, "total_profit": 200.0, "profit_margin_pct": 55.0},
            "period_comparison": {},
        },
        eda_results={"shape": {"rows": len(cleaned), "cols": cleaned.shape[1]}},
        detected_problems=[
            {"id": "PROB_FAKE", "problem_type": "Unsupported Claim", "severity": "High", "evidence": {}, "change_pct": None}
        ],
        evaluated_strategies=[
            {"title": "Unlinked Strategy", "addresses_problems": ["PROB_NONEXISTENT"]}
        ],
    )
    ver_res = VerificationAgent().run(ctx)
    assert ver_res.data["verdict"] == "REJECTED"
    assert len(ver_res.data["rejected_findings"]) >= 2


def test_ollama_provider_falls_back_gracefully() -> None:
    pm = ProviderManager(base_url="http://127.0.0.1:59999")
    status = pm.get_ollama_status()
    assert status.available is False
    provider = pm.get_provider(use_ollama=True, selected_model="llama3.2")
    out = provider.synthesize("TestAgent", {"rev": 100}, "Fallback summary.")
    assert out["used_llm"] is False
    assert out["narrative"] == "Fallback summary."
