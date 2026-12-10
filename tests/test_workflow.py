from run_workflow import run_budgetpilot
from src.workflow.graph import build_workflow


def test_build_workflow_compiles():
    app = build_workflow()
    assert app is not None


def test_workflow_end_to_end_success(tmp_path):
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

    result = run_budgetpilot(
        file_path=str(csv_file),
        budgets={"Transport": 1000.0},
        target_savings=200.0,
    )

    assert result["error"] is None
    assert result["pipeline_results"] is not None
    assert "analysis" in result["pipeline_results"]
    assert "saving_plan" in result["pipeline_results"]
    assert result["pipeline_results"]["analysis"]["total_spent"] == 1270.0
    assert result["pipeline_results"]["saving_plan"]["total_potential_savings"] > 0


def test_workflow_routes_to_error_handler_on_missing_file():
    result = run_budgetpilot(file_path="non_existent_file_12345.csv")

    assert result["error"] is not None
    assert result["pipeline_results"] is None


def test_workflow_routes_to_error_handler_on_invalid_transactions(tmp_path):
    bad_csv = tmp_path / "invalid.csv"
    bad_csv.write_text(
        "date,description,amount\n"
        "invalid-date,Broken row,-100\n",
        encoding="utf-8",
    )


    result = run_budgetpilot(file_path=str(bad_csv))
    assert result["error"] is not None

    