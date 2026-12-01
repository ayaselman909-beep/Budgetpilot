from langgraph.graph import StateGraph,START,END
from src.workflow.state import WorkflowState
from src.workflow.nodes import ingestion_node, categorization_node, analysis_node, saving_plan_node, error_handler_node
from src.workflow.routing import check_ingestion

def build_workflow():
    workflow = StateGraph(WorkflowState)

    workflow.add_node("ingestion", ingestion_node)
    workflow.add_node("categorization", categorization_node)
    workflow.add_node("analysis", analysis_node)
    workflow.add_node("saving_plan", saving_plan_node)
    workflow.add_node("error_handler", error_handler_node)

    workflow.add_edge(START, "ingestion")
    workflow.add_conditional_edges("ingestion",check_ingestion,{"success":"categorization","error":"error_handler"})
    workflow.add_edge("error_handler", END)
    workflow.add_edge("categorization", "analysis")
    workflow.add_edge("analysis", "saving_plan")
    workflow.add_edge("saving_plan", END)

    return workflow.compile()