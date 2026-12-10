from src.workflow.graph import build_workflow

def run_budgetpilot(file_path , budgets=None , target_savings=None):
    app = build_workflow()
    initial_state = {
        "file_path": file_path,
        "budgets": budgets,
        "target_savings": target_savings,
        "pipeline_results": None,
        "error": None
    }
    return app.invoke(initial_state)

if __name__ == "__main__":
    result = run_budgetpilot(
        file_path="data/sample_transactions.csv",
        budgets={"Food":3000,"Transport":1000,"Shopping":2000},
        target_savings=1000
    )
    print("\nWorkflow finished!")
    if result.get("error"):
        print("\nError: ", result["error"])
    else:    
        print("\nsaving plan: ", result["pipeline_results"]["saving_plan"])