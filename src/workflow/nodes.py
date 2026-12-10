from src.ingestion import process_transactions
from src.categorization import categorize_pipeline_result
from src.analysis import analyze_pipeline_result
from src.saving_plan import recommend_pipeline_result

def ingestion_node(state):
    """load and validate transactions """
    try:
        result = process_transactions(state["file_path"])
        if result["valid_transactions"].empty:
            return {
                "pipeline_results": result,
                "error": "No valid transactions found in the provided file.",
            }
        return {
            "pipeline_results": result,
            "error": None,
        }
    except Exception as e:
        return {
            "pipeline_results": None,
            "error": str(e),
        }

def categorization_node(state):
    """categorize valid transactions """
    result = categorize_pipeline_result(state["pipeline_results"])
    return {
        "pipeline_results": result
    }

def analysis_node(state):
    """analyze categorized transactions """
    result = analyze_pipeline_result(
        state["pipeline_results"],
        budgets=state.get("budgets"))
    return {
        "pipeline_results": result
    }

def saving_plan_node(state):
    """generate saving recommendations  """
    result = recommend_pipeline_result(
        state["pipeline_results"],
        target_savings=state.get("target_savings"))
    return {
        "pipeline_results": result
    }

def error_handler_node(state):
    """handle errors in the workflow"""
    error_message = state.get("error")
    return {
        "error": error_message or "Ingestion failed. Please check your input file."
    }