def check_ingestion(state):
    """check whether ingestion succeeded"""
    if state.get("error"):
        return "error"
    
    if not state.get("pipeline_results"):
        return "error"
    
    return "success"