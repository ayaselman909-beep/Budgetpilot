import json
import pandas as pd
import pytest

from src.ingestion import process_transactions
from src.analysis import analyze_pipeline_result, analyze_transactions, detect_anomalies
from src.categorization import categorize_pipeline_result


def _sample_categorized_df():
    return pd.DataFrame(
        [
            {"date": pd.Timestamp("2026-11-01"), "description": "Koshary", "amount": 60.0, "category": "Food", "needs_review": False},
            {"date": pd.Timestamp("2026-11-02"), "description": "Supermarket", "amount": 250.0, "category": "Food", "needs_review": False},
            {"date": pd.Timestamp("2026-11-03"), "description": "Burger", "amount": 190.0, "category": "Food", "needs_review": False},
            {"date": pd.Timestamp("2026-11-04"), "description": "Coffee", "amount": 50.0, "category": "Food", "needs_review": False},
            {"date": pd.Timestamp("2026-11-05"), "description": "Metro", "amount": 20.0, "category": "Transport", "needs_review": False},
            {"date": pd.Timestamp("2026-11-06"), "description": "Bus", "amount": 25.0, "category": "Transport", "needs_review": False},
            {"date": pd.Timestamp("2026-11-07"), "description": "Metro", "amount": 20.0, "category": "Transport", "needs_review": False},
            {"date": pd.Timestamp("2026-11-08"), "description": "Microbus", "amount": 35.0, "category": "Transport", "needs_review": False},
            # Anomaly in Transport (normal is ~20-35, 600 is a huge spike)
            {"date": pd.Timestamp("2026-11-09"), "description": "Intercity Private Car", "amount": 600.0, "category": "Transport", "needs_review": False},
            # Normal high expense in Bills (should NOT be flagged as anomaly since it's the only bill and within budget)
            {"date": pd.Timestamp("2026-11-10"), "description": "Internet Bill", "amount": 400.0, "category": "Bills", "needs_review": False},
            {"date": pd.Timestamp("2026-11-11"), "description": "Mystery Store", "amount": 150.0, "category": "Other", "needs_review": True},
        ]
    )


def test_analyze_transactions_totals_and_budgets():
    df = _sample_categorized_df()
    budgets = {
        "Food": 500.0,       # Spent 550 -> exceeded
        "Transport": 800.0,  # Spent 700 -> 87.5% -> warning
        "Bills": 1000.0,     # Spent 400 -> 40.0% -> safe
        "Shopping": 300.0,   # Spent 0   -> 0.0%  -> safe
    }

    res = analyze_transactions(df, budgets=budgets)

    assert res["total_spent"] == 1800.0
    assert res["transaction_count"] == 11
    assert res["spent_by_category"]["Transport"] == 700.0
    assert res["spent_by_category"]["Food"] == 550.0

    assert res["exceeded_categories"] == ["Food"]
    assert res["warning_categories"] == ["Transport"]
    assert res["unbudgeted_categories"] == ["Other"]

    assert res["budget_comparison"]["Food"]["status"] == "exceeded"
    assert res["budget_comparison"]["Food"]["exceeded_amount"] == 50.0
    assert res["budget_comparison"]["Food"]["remaining"] == -50.0

    assert res["budget_comparison"]["Transport"]["status"] == "warning"
    assert res["budget_comparison"]["Transport"]["utilization_pct"] == 87.5

    assert res["budget_comparison"]["Bills"]["status"] == "safe"
    assert res["budget_comparison"]["Shopping"]["status"] == "safe"
    assert res["budget_comparison"]["Other"]["status"] == "unbudgeted"

    assert res["has_budget_exceeded"] is True
    assert res["data_quality"]["needs_review_count"] == 1
    assert res["data_quality"]["unclassified_count"] == 1
    assert res["data_quality"]["unclassified_spend"] == 150.0


def test_anomaly_detection_category_aware():
    df = _sample_categorized_df()
    anomalies = detect_anomalies(df)

    assert len(anomalies) == 1
    assert anomalies[0]["category"] == "Transport"
    assert anomalies[0]["amount"] == 600.0
    assert anomalies[0]["description"] == "Intercity Private Car"
    assert "Transport" in anomalies[0]["reason"]


def test_anomaly_detection_zero_iqr_edge_case():
    df = pd.DataFrame(
        [
            {"date": "2026-11-01", "description": "Coffee", "amount": 50.0, "category": "Food"},
            {"date": "2026-11-02", "description": "Coffee", "amount": 50.0, "category": "Food"},
            {"date": "2026-11-03", "description": "Coffee", "amount": 50.0, "category": "Food"},
            {"date": "2026-11-04", "description": "Coffee", "amount": 50.0, "category": "Food"},
            {"date": "2026-11-05", "description": "Catering Dinner", "amount": 900.0, "category": "Food"},
        ]
    )
    anomalies = detect_anomalies(df)
    assert len(anomalies) == 1
    assert anomalies[0]["amount"] == 900.0
    assert anomalies[0]["detection_method"] == "zscore"


def test_small_category_budget_spike_anomaly():
    df = pd.DataFrame(
        [
            {"date": "2026-11-01", "description": "Luxury Jacket", "amount": 900.0, "category": "Shopping"},
        ]
    )
    anomalies = detect_anomalies(df, budgets={"Shopping": 1000.0})
    assert len(anomalies) == 1
    assert anomalies[0]["detection_method"] == "budget_spike"
    assert anomalies[0]["severity"] == "high"


def test_empty_dataframe_handling():
    empty_df = pd.DataFrame(columns=["date", "description", "amount", "category"])
    res = analyze_transactions(empty_df, budgets={"Food": 1000.0})

    assert res["total_spent"] == 0.0
    assert res["transaction_count"] == 0
    assert res["anomalies"] == []
    assert res["has_anomalies"] is False
    assert res["has_budget_exceeded"] is False
    assert res["budget_comparison"]["Food"]["remaining"] == 1000.0


def test_missing_columns_raises_error():
    bad_df = pd.DataFrame([{"date": "2026-11-01", "amount": 100.0}])
    with pytest.raises(ValueError, match="Missing required columns"):
        analyze_transactions(bad_df)


def test_json_serializable_output():
    df = _sample_categorized_df()
    res = analyze_transactions(df, budgets={"Food": 500.0, "Transport": 800.0})
    serialized = json.dumps(res)
    assert isinstance(serialized, str)
    assert '"total_spent": 1800.0' in serialized


def test_case_insensitive_budget_matching():
    df = pd.DataFrame(
        [
            {"date": "2026-11-01", "description": "Lunch", "amount": 600.0, "category": "Food"},
        ]
    )
    # User enters lowercase 'food' with extra spaces in the Form
    res = analyze_transactions(df, budgets={"  food ": 500.0})

    assert "Food" in res["budget_comparison"]
    assert "food" not in res["budget_comparison"]
    assert res["exceeded_categories"] == ["Food"]
    assert res["budget_comparison"]["Food"]["exceeded_amount"] == 100.0


def test_end_to_end_categorization_to_analysis_pipeline(tmp_path):
    csv_file = tmp_path / "expenses.csv"
    csv_file.write_text(
        "date,description,amount\n"
        "2026-11-01,Uber ride,80\n"
        "2026-11-02,Uber ride,85\n"
        "2026-11-03,Uber ride,75\n"
        "2026-11-04,Uber ride,80\n"
        "2026-11-05,Uber VIP Airport,950\n",
        encoding="utf-8",
    )

    ingestion_out = process_transactions(str(csv_file))
    # Run against the project's actual categories.json
    cat_out = categorize_pipeline_result(ingestion_out, use_llm=False)

    # Detect whichever category name categories.json assigned to Uber
    assigned_category = cat_out["valid_transactions"]["category"].iloc[0]
    analysis_out = analyze_pipeline_result(cat_out, budgets={assigned_category: 1000.0})

    assert "analysis" in analysis_out
    assert analysis_out["analysis"]["total_spent"] == 1270.0
    assert analysis_out["analysis"]["has_budget_exceeded"] is True
    assert analysis_out["analysis"]["has_anomalies"] is True