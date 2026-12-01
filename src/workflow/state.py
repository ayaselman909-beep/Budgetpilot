from typing import TypedDict,Any

class WorkflowState(TypedDict):
   file_path: str
   budgets:dict[str, float] | None
   target_savings: float | None
   pipeline_results: dict[str, Any] | None
   error: str | None