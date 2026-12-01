import json
import pandas as pd
import pytest

from src.analysis import analyze_pipeline_result, analyze_transactions
from src.categorization import categorize_pipeline_result
from src.ingestion import process_transactions
from src.saving_plan import generate_saving_plan, recommend_pipeline_result


def _sample_analysis():
    df = pd.DataFrame(
        [
            {"date": "2026-11-01", "description": "Burger", "amount": 200.0, "category": "Food"},
            {"date": "2026-11-02", "description": "Pizza", "amount": 250.0, "category": "Food"},
            {"date": "2026-11-03", "description": "Steak", "amount": 300.0, "category": "Food"},
            {"date": "2026-11-04", "description": "Coffee", "amount": 50.0, "category": "Food"},
            # Transport has normal rides + 1 huge anomaly of 600
            {"date": "2026-11-05", "description": "Metro", "amount": 25.0, "category": "Transport"},
            {"date": "2026-11-06", "description": "Bus", "amount": 25.0, "category": "Transport"},
            {"date": "2026-11-07", "description": "Metro", "amount": 25.0, "category": "Transport"},
            {"date": "2026-11-08", "description": "Bus", "amount": 25.0, "category": "Transport"},
            {"date": "2026-11-09", "description": "Private Intercity Car", "amount": 600.0, "category": "Transport"},
            # Essential Bills within warning/safe limits
            {"date": "2026-11-10", "description": "Electricity & Internet", "amount": 850.0, "category": "Bills"},
            # Unbudgeted spend
            {"date": "2026-11-11", "description": "Misc Gift", "amount": 200.0, "category": "Other"},
        ]
    )
    budgets = {
        "Food": 600.0,       # Spent 800 -> exceeded by 200
        "Transport": 200.0,  # Spent 700 (100 recurring + 600 anomaly) -> exceeded by 500
        "Bills": 1000.0,     # Spent 850 -> warning (85%), essential
    }
    return analyze_transactions(df, budgets=budgets)


def test_saving_plan_calculations_and_priorities():
    analysis = _sample_analysis()
    plan = generate_saving_plan(analysis, use_llm=False)

    # Transport saves 500 (700 -> 200), Food saves 200 (800 -> 600), Other saves 20 (200 -> 180), Bills protected (0)
    assert plan["total_current_spent"] == 2550.0
    assert plan["total_potential_savings"] == 720.0
    assert plan["projected_total_spent"] == 1830.0
    assert plan["reducible_categories"] == ["Transport", "Food", "Other"]

    assert plan["category_plans"]["Transport"]["action"] == "eliminate_anomaly"
    assert plan["category_plans"]["Transport"]["recommended_budget"] == 200.0

    assert plan["category_plans"]["Food"]["action"] == "cut_excess"
    assert plan["category_plans"]["Food"]["recommended_budget"] == 600.0

    assert plan["category_plans"]["Bills"]["is_essential"] is True
    assert plan["category_plans"]["Bills"]["suggested_savings"] == 0.0
    assert plan["category_plans"]["Bills"]["recommended_budget"] == 1000.0

    assert plan["category_plans"]["Other"]["action"] == "set_budget_cap"
    assert plan["category_plans"]["Other"]["recommended_budget"] == 180.0
    assert len(plan["recommendations"]) >= 3


def test_target_savings_tracking():
    analysis = _sample_analysis()

    met_plan = generate_saving_plan(analysis, target_savings=500.0, use_llm=False)
    assert met_plan["target_met"] is True
    assert met_plan["savings_gap"] == 0.0

    unmet_plan = generate_saving_plan(analysis, target_savings=1500.0, use_llm=False)
    assert unmet_plan["target_met"] is False
    assert unmet_plan["savings_gap"] > 0.0


def test_llm_integration_with_mock_provider():
    class DummyLLM:
        def __init__(self):
            self.called = False

        def invoke(self, prompt):
            self.called = True
            assert "720.0" in prompt
            return json.dumps(
                {
                    "executive_summary": "You can save 720.00 by capping Transport and Food.",
                    "recommendations": [
                        "Avoid the 600.00 Transport spike to save 500.00.",
                        "Trim Food from 800.00 to 600.00 to save 200.00.",
                    ],
                }
            )

    analysis = _sample_analysis()
    dummy = DummyLLM()
    plan = generate_saving_plan(analysis, use_llm=True, llm=dummy)

    assert dummy.called is True
    assert plan["llm_used"] is True
    assert plan["llm_status"] == "success"
    assert "720.00" in plan["executive_summary"]
    assert len(plan["recommendations"]) == 2


def test_unreachable_ollama_falls_back_cleanly():
    analysis = _sample_analysis()
    plan = generate_saving_plan(
        analysis,
        use_llm=True,
        ollama_url="http://127.0.0.1:9",  # closed port
    )
    assert plan["llm_used"] is False
    assert plan["llm_status"] == "fallback"
    assert plan["total_potential_savings"] == 720.0
    assert len(plan["recommendations"]) > 0


def test_empty_analysis_handling():
    empty_df = pd.DataFrame(columns=["date", "description", "amount", "category"])
    analysis = analyze_transactions(empty_df, budgets={"Food": 500.0})
    plan = generate_saving_plan(analysis, use_llm=False)

    assert plan["total_current_spent"] == 0.0
    assert plan["total_potential_savings"] == 0.0
    assert plan["reducible_categories"] == []


def test_json_serializable_output():
    analysis = _sample_analysis()
    plan = generate_saving_plan(analysis, use_llm=False)
    serialized = json.dumps(plan)
    assert isinstance(serialized, str)
    assert '"total_potential_savings": 720.0' in serialized


def test_full_four_stage_pipeline_end_to_end(tmp_path):
    csv_file = tmp_path / "full_flow.csv"
    csv_file.write_text(
        "date,description,amount\n"
        "2026-11-01,Uber ride,80\n"
        "2026-11-02,Uber ride,85\n"
        "2026-11-03,Uber ride,75\n"
        "2026-11-04,Uber ride,80\n"
        "2026-11-05,Uber VIP Airport,950\n",
        encoding="utf-8",
    )

    step1 = process_transactions(str(csv_file))
    step2 = categorize_pipeline_result(step1, use_llm=False)
    assigned_cat = step2["valid_transactions"]["category"].iloc[0]

    step3 = analyze_pipeline_result(step2, budgets={assigned_cat: 1000.0})
    step4 = recommend_pipeline_result(step3, target_savings=200.0, use_llm=False)

    assert "saving_plan" in step4
    assert step4["saving_plan"]["total_current_spent"] == 1270.0
    assert step4["saving_plan"]["total_potential_savings"] == 270.0
    assert step4["saving_plan"]["target_met"] is True