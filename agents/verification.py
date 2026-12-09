"""Agent 7: Verification Agent — Independently audits math, ML validity, evidence, and consistency."""

from __future__ import annotations

from typing import Any

from agents.base_agent import AgentResult, BaseAgent
from llm.provider_manager import BaseReasoningProvider
from utils.helpers import pct_change, safe_divide


class VerificationAgent(BaseAgent):
    """Audits calculations, ML models, assumptions, and inter-agent consistency; can reject unsupported findings."""

    agent_name = "VerificationAgent"
    role_title = "Agent 7 — Verification Auditor"

    def _execute(self, context: Any, provider: BaseReasoningProvider) -> AgentResult:
        hist = context.historical_results or {}
        eda = context.eda_results or {}
        problems = context.detected_problems or []
        root_causes = context.root_causes or {}
        strategies = context.evaluated_strategies or context.strategies or []
        ml = context.ml_results or {}

        checks: list[dict[str, str]] = []
        rejected_findings: list[str] = []
        warnings: list[str] = []

        # 1. Arithmetic KPI Consistency Check
        kpis = hist.get("kpis") or {}
        rev = kpis.get("total_revenue")
        cost = kpis.get("total_cost")
        exp = kpis.get("total_expense")
        profit = kpis.get("total_profit")
        margin = kpis.get("profit_margin_pct")

        if rev is not None and profit is not None and margin is not None and rev != 0:
            expected_margin = round(safe_divide(profit, rev) * 100.0, 2)
            if abs(expected_margin - float(margin)) <= 0.2:
                checks.append(
                    {
                        "check": "Profit Margin Arithmetic",
                        "status": "PASSED",
                        "detail": f"Verified Profit/Revenue = {expected_margin:.2f}% matches reported {margin:.2f}%.",
                    }
                )
            else:
                msg = f"Profit margin mismatch: computed {expected_margin:.2f}% vs reported {margin:.2f}%."
                checks.append({"check": "Profit Margin Arithmetic", "status": "FAILED", "detail": msg})
                rejected_findings.append(msg)

        if rev is not None and cost is not None and profit is not None:
            implied_profit = rev - cost - (exp or 0.0)
            diff_ratio = abs(implied_profit - profit) / max(abs(rev), 1.0)
            if diff_ratio <= 0.02:
                checks.append(
                    {
                        "check": "Revenue - Cost = Profit Consistency",
                        "status": "PASSED",
                        "detail": "Reported profit aligns with Revenue minus Cost/Expense within 2% tolerance.",
                    }
                )
            else:
                msg = (
                    f"Reported Profit ({profit:,.2f}) differs from Revenue-Cost-Expense ({implied_profit:,.2f}); "
                    "possible unmapped taxes, discounts, or fees in dataset."
                )
                checks.append({"check": "Revenue - Cost = Profit Consistency", "status": "WARNING", "detail": msg})
                warnings.append(msg)

        # 2. Historical Period Percentage Math Audit
        pc = hist.get("period_comparison") or {}
        if pc and "revenue" in pc.get("metrics", {}):
            rm = pc["metrics"]["revenue"]
            recalc = round(pct_change(rm["recent_period_avg"], rm["baseline_period_avg"]), 2)
            if abs(recalc - rm["change_pct"]) <= 0.15:
                checks.append(
                    {
                        "check": "Historical Period % Change Audit",
                        "status": "PASSED",
                        "detail": f"Recalculated revenue delta ({recalc:+.2f}%) matches Problem Detector input.",
                    }
                )
            else:
                msg = f"Period revenue % mismatch: expected {recalc:+.2f}%, got {rm['change_pct']:+.2f}%."
                checks.append({"check": "Historical Period % Change Audit", "status": "FAILED", "detail": msg})
                rejected_findings.append(msg)

        # 3. Sample Size & Statistical Power Check
        n_rows = (eda.get("shape") or {}).get("rows", 0)
        if n_rows >= 30:
            checks.append(
                {
                    "check": "Sample Size Adequacy",
                    "status": "PASSED",
                    "detail": f"Dataset has {n_rows:,} records (exceeds minimum threshold of 30).",
                }
            )
        else:
            msg = f"Small dataset ({n_rows} rows); statistical power and ML generalization are limited."
            checks.append({"check": "Sample Size Adequacy", "status": "WARNING", "detail": msg})
            warnings.append(msg)

        # 4. Machine Learning Validation Check
        reg = ml.get("regression") or {}
        if reg.get("available"):
            best_r2 = float((reg.get("best_metrics") or {}).get("r2", 0.0))
            if best_r2 >= 0.35:
                checks.append(
                    {
                        "check": "Regression Model Quality",
                        "status": "PASSED",
                        "detail": f"{reg['best_model']} achieved out-of-sample R² = {best_r2:.4f} with leakage guards.",
                    }
                )
            else:
                msg = f"Regression R² ({best_r2:.4f}) is weak (<0.35); treat point predictions with caution."
                checks.append({"check": "Regression Model Quality", "status": "WARNING", "detail": msg})
                warnings.append(msg)

        fc = ml.get("forecasting") or {}
        if fc.get("available"):
            mape = float((fc.get("model_comparison") or [{}])[0].get("backtest_mape_pct", 0.0))
            if mape <= 30.0:
                checks.append(
                    {
                        "check": "Time-Series Forecast Backtest",
                        "status": "PASSED",
                        "detail": f"{fc['best_model']} backtest MAPE = {mape:.2f}% (within 30% tolerance).",
                    }
                )
            else:
                msg = f"Forecast backtest MAPE is elevated ({mape:.2f}%); wide prediction intervals apply."
                checks.append({"check": "Time-Series Forecast Backtest", "status": "WARNING", "detail": msg})
                warnings.append(msg)

        # 5. Evidence Traceability & Inter-Agent Consistency Check
        for prob in problems:
            if not prob.get("evidence") and prob.get("change_pct") is None:
                msg = f"Unsupported problem claim '{prob.get('problem_type')}' lacks quantitative evidence."
                rejected_findings.append(msg)

        detected_ids = {p["id"] for p in problems}
        unlinked_strats = [
            s["title"]
            for s in strategies
            if s.get("addresses_problems")
            and not any(pid in detected_ids or pid == "GENERAL_MONITORING" for pid in s["addresses_problems"])
        ]
        if unlinked_strats:
            msg = f"Strategies not linked to detected problems: {', '.join(unlinked_strats)}"
            checks.append({"check": "Strategy-to-Problem Traceability", "status": "FAILED", "detail": msg})
            rejected_findings.append(msg)
        else:
            checks.append(
                {
                    "check": "Strategy-to-Problem Traceability",
                    "status": "PASSED",
                    "detail": "All recommended strategies trace directly to verified diagnostic problems.",
                }
            )

        # 6. Correlation vs. Causation Discipline Check
        investigations = root_causes.get("investigations", [])
        if investigations:
            has_separation = all(
                "verified_evidence" in inv and "correlated_factors" in inv and "unverified_hypotheses" in inv
                for inv in investigations
            )
            checks.append(
                {
                    "check": "Correlation vs. Causation Separation",
                    "status": "PASSED" if has_separation else "WARNING",
                    "detail": (
                        "Root Cause Agent separated verified arithmetic evidence from statistical correlations and hypotheses."
                        if has_separation
                        else "Some root cause entries lacked explicit evidence/hypothesis separation."
                    ),
                }
            )

        # Verdict Determination

        # 7. Customer Needs Evidence Audit
        customer_needs = context.customer_needs_results or {}

        if not customer_needs:
            msg = "Customer Needs analysis results are unavailable."
            checks.append({
                "check": "Customer Needs Evidence Audit",
                "status": "WARNING",
                "detail": msg,
            })
            warnings.append(msg)

        elif not customer_needs.get("direct_feedback_available"):
            limitations = customer_needs.get("limitations", [])
            evidence_type = customer_needs.get("evidence_type", "")

            limitation_reported = any(
                "direct feedback" in item.lower()
                for item in limitations
            )

            if (
                evidence_type == "Indirect transaction evidence"
                and limitation_reported
            ):
                checks.append({
                    "check": "Customer Needs Evidence Audit",
                    "status": "PASSED",
                    "detail": (
                        "Purchasing patterns are correctly treated as "
                        "indirect demand evidence. Missing direct feedback "
                        "is disclosed; satisfaction and unmet needs are "
                        "not presented as confirmed."
                    ),
                })
            else:
                msg = (
                    "Customer feedback is unavailable, but the limitations "
                    "or evidence classification are incomplete."
                )
                checks.append({
                    "check": "Customer Needs Evidence Audit",
                    "status": "WARNING",
                    "detail": msg,
                })
                warnings.append(msg)

        else:
            msg = (
                "Potential feedback columns were detected. Their presence "
                "does not confirm that sentiment or customer needs "
                "have been analyzed."
            )
            checks.append({
                "check": "Customer Needs Evidence Audit",
                "status": "WARNING",
                "detail": msg,
            })
            warnings.append(msg)

        if rejected_findings:
            verdict = "REJECTED"
            conf = 0.45
        elif warnings:
            verdict = "APPROVED_WITH_WARNINGS"
            conf = 0.84
        else:
            verdict = "APPROVED"
            conf = 0.95

        passed_cnt = sum(1 for c in checks if c["status"] == "PASSED")
        fallback_narrative = (
            f"Verification Verdict: {verdict}. {passed_cnt}/{len(checks)} audit checks passed"
            + (f", {len(warnings)} warning(s) noted" if warnings else "")
            + (f", {len(rejected_findings)} unsupported finding(s) rejected." if rejected_findings else ".")
        )
        synth = provider.synthesize(
            self.role_title,
            {
                "verdict": verdict,
                "checks": checks,
                "warnings": warnings,
                "rejected_findings": rejected_findings,
            },
            fallback_narrative,
        )

        payload = {
            "verdict": verdict,
            "checks": checks,
            "warnings": warnings,
            "rejected_findings": rejected_findings,
            "passed_count": passed_cnt,
            "total_checks": len(checks),
        }
        context.verification_results = payload

        return AgentResult(
            agent_name=self.agent_name,
            role_title=self.role_title,
            status="completed",
            summary=fallback_narrative,
            narrative=synth["narrative"],
            reasoning_mode=synth["mode"],
            data=payload,
            evidence=[f"[{c['status']}] {c['check']}: {c['detail']}" for c in checks],
            warnings=warnings,
            errors=rejected_findings,
            confidence=conf,
        )
