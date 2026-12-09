
import pytest

from analysis.decision_simulator import run_decision_simulation


@pytest.fixture
def historical_results():
    return {
        "kpis": {
            "total_revenue": 100000,
            "total_cost": 40000,
            "total_expense": 10000,
            "total_profit": 50000,
        }
    }


def test_profitable_scenario(historical_results):
    result = run_decision_simulation(
        historical_results,
        [
            {
                "name": "Marketing Expansion",
                "revenue_change_pct": 20,
                "cost_change_pct": 10,
            }
        ],
    )

    assert result["available"] is True
    scenario = result["scenarios"][0]

    assert scenario["revenue"] == 120000
    assert scenario["cost"] == 55000
    assert scenario["profit"] == 65000
    assert scenario["profit_change"] == 15000
    assert scenario["opportunity_or_risk"] == "Opportunity"


def test_risky_scenario(historical_results):
    result = run_decision_simulation(
        historical_results,
        [
            {
                "name": "High Spending",
                "revenue_change_pct": 5,
                "cost_change_pct": 30,
            }
        ],
    )

    scenario = result["scenarios"][0]

    assert scenario["profit"] == 40000
    assert scenario["profit_change"] == -10000
    assert scenario["opportunity_or_risk"] == "Risk"


def test_missing_revenue_returns_unavailable():
    result = run_decision_simulation(
        {"kpis": {"total_cost": 1000}},
        [],
    )

    assert result["available"] is False


def test_invalid_scenario_is_skipped(historical_results):
    result = run_decision_simulation(
        historical_results,
        [
            {
                "name": "Invalid Scenario",
                "revenue_change_pct": 900,
                "cost_change_pct": 10,
            }
        ],
    )

    assert result["available"] is True
    assert len(result["scenarios"]) == 0
    assert len(result["errors"]) == 1


def test_scenarios_are_ranked_by_profit(historical_results):
    result = run_decision_simulation(
        historical_results,
        [
            {
                "name": "Small Growth",
                "revenue_change_pct": 5,
                "cost_change_pct": 5,
            },
            {
                "name": "Strong Growth",
                "revenue_change_pct": 20,
                "cost_change_pct": 5,
            },
        ],
    )

    ranked = result["ranked_scenarios"]

    assert ranked[0]["scenario"] == "Strong Growth"
    assert ranked[1]["scenario"] == "Small Growth"
