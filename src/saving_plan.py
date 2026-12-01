import json
import math
import os
from typing import Any, Dict, List, Optional, Sequence
from urllib.request import Request, urlopen

DEFAULT_ESSENTIAL_CATEGORIES = {
    "bills",
    "utilities",
    "rent",
    "housing",
    "healthcare",
    "medical",
    "insurance",
    "education",
}


class SavingPlanLLMError(RuntimeError):
    """Raised when the LLM provider is unreachable or returns invalid output."""


def _env_bool(name: str, default: bool = False) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return str(val).strip().lower() in {"1", "true", "yes", "on"}


def _to_native_float(value: Any, decimals: int = 2) -> float:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return 0.0
    return round(float(value), decimals)


def _validate_analysis_input(analysis_result: Dict[str, Any]) -> None:
    if not isinstance(analysis_result, dict):
        raise TypeError("Expected 'analysis_result' to be a dictionary.")

    required_keys = {"total_spent", "spent_by_category", "budget_comparison"}
    missing = [k for k in required_keys if k not in analysis_result]
    if missing:
        raise ValueError(f"Missing required keys in analysis_result: {missing}")


def _call_llm_for_advice(
    summary_payload: Dict[str, Any],
    llm: Any = None,
    model: Optional[str] = None,
    base_url: Optional[str] = None,
) -> Dict[str, Any]:
    prompt = (
        "You are BudgetPilot, a practical personal finance advisor.\n"
        "Based strictly on the verified financial numbers below, write a concise executive summary "
        "and 3 to 5 specific, actionable saving recommendations citing the exact figures.\n"
        "Do NOT invent or alter any numbers.\n"
        f"Data: {json.dumps(summary_payload, ensure_ascii=False)}\n"
        'Return ONLY valid JSON in this exact schema: '
        '{"executive_summary": "...", "recommendations": ["...", "..."]}'
    )

    if llm is not None:
        resp = llm.invoke(prompt)
        raw_content = getattr(resp, "content", resp)
    else:
        url = f"{(base_url or 'http://localhost:11434').rstrip('/')}/api/chat"
        payload = {
            "model": model or "llama3.2:latest",
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.2},
        }
        req = Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(req, timeout=60) as r:
                parsed = json.loads(r.read().decode("utf-8"))
        except OSError as exc:
            raise SavingPlanLLMError("Ollama is unreachable") from exc
        raw_content = parsed.get("message", {}).get("content", "{}")

    data = json.loads(raw_content) if isinstance(raw_content, str) else raw_content
    if not isinstance(data, dict):
        raise SavingPlanLLMError("LLM response is not a JSON object.")

    exec_summary = str(data.get("executive_summary", "")).strip()
    recs = data.get("recommendations", [])
    if not isinstance(recs, list) or not recs:
        raise SavingPlanLLMError("LLM response missing recommendations list.")

    clean_recs = [str(item).strip() for item in recs if str(item).strip()]
    if not exec_summary or not clean_recs:
        raise SavingPlanLLMError("LLM returned empty summary or recommendations.")

    return {
        "executive_summary": exec_summary,
        "recommendations": clean_recs,
    }


def _build_deterministic_advice(
    total_spent: float,
    total_budget: Optional[float],
    total_potential_savings: float,
    projected_total_spent: float,
    category_plans: Dict[str, Dict[str, Any]],
    anomalies: List[Dict[str, Any]],
    target_savings: Optional[float] = None,
    target_met: Optional[bool] = None,
) -> Dict[str, Any]:
    """Generate grounded, number-exact recommendations without requiring an active LLM."""
    if total_spent <= 0:
        return {
            "executive_summary": "No expenses were recorded for this period. Your budgets remain intact.",
            "recommendations": [
                "Keep logging your daily transactions to track spending patterns against your planned budgets."
            ],
        }

    savings_pct = round((total_potential_savings / total_spent) * 100, 1) if total_spent > 0 else 0.0
    if total_potential_savings > 0:
        exec_summary = (
            f"You spent {total_spent:.2f} in total. By following the category adjustments below, "
            f"you can save {total_potential_savings:.2f} ({savings_pct}% of total spending), "
            f"bringing projected spending down to {projected_total_spent:.2f}."
        )
    else:
        exec_summary = (
            f"You spent {total_spent:.2f} in total, and all categories are currently within healthy limits."
        )

    recommendations: List[str] = []

    # Sort reducible categories by highest suggested savings first
    reducible = sorted(
        [plan for plan in category_plans.values() if plan["suggested_savings"] > 0],
        key=lambda x: x["suggested_savings"],
        reverse=True,
    )

    for plan in reducible:
        cat = plan["category"]
        cur_spent = plan["current_spent"]
        rec_budget = plan["recommended_budget"]
        save_amt = plan["suggested_savings"]
        action = plan["action"]

        if action == "eliminate_anomaly":
            recommendations.append(
                f"Prevent the one-off spending spike in '{cat}' (currently {cur_spent:.2f}) to save "
                f"{save_amt:.2f} while keeping your budget at {rec_budget:.2f}."
            )
        elif action == "cut_excess":
            recommendations.append(
                f"Reduce '{cat}' spending from {cur_spent:.2f} to your budget target of {rec_budget:.2f} "
                f"to save {save_amt:.2f} ({plan['reduction_pct']:.1f}% reduction)."
            )
        elif action == "set_budget_cap":
            recommendations.append(
                f"Set a formal budget cap of {rec_budget:.2f} for unbudgeted category '{cat}' "
                f"(currently {cur_spent:.2f}) to save {save_amt:.2f}."
            )
        else:
            recommendations.append(
                f"Trim '{cat}' from {cur_spent:.2f} to {rec_budget:.2f} to save {save_amt:.2f} "
                f"({plan['reduction_pct']:.1f}% reduction)."
            )

    if anomalies and not any(p["action"] == "eliminate_anomaly" for p in reducible):
        top_anom = anomalies[0]
        recommendations.append(
            f"Review the unusual transaction '{top_anom['description']}' ({top_anom['amount']:.2f}) "
            f"in '{top_anom['category']}' to avoid recurring spikes."
        )

    if target_savings is not None and target_met is False:
        gap = _to_native_float(target_savings - total_potential_savings)
        recommendations.append(
            f"Your target savings of {target_savings:.2f} exceeds standard category trims by {gap:.2f}; "
            f"consider pausing non-essential purchases to close the gap."
        )

    if not recommendations:
        recommendations.append(
            "Maintain your current spending pace and allocate any remaining budget surplus directly into savings."
        )

    return {
        "executive_summary": exec_summary,
        "recommendations": recommendations,
    }


def generate_saving_plan(
    analysis_result: Dict[str, Any],
    target_savings: Optional[float] = None,
    essential_categories: Optional[Sequence[str]] = None,
    warning_trim_rate: float = 0.10,
    unbudgeted_trim_rate: float = 0.10,
    safe_discretionary_trim_rate: float = 0.10,
    use_llm: Optional[bool] = None,
    llm: Any = None,
    llm_model: Optional[str] = None,
    ollama_url: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Compute a deterministic, category-level saving plan and recommended budgets
    from Person 3's analysis output, then generate grounded recommendations
    via LLM (with deterministic fallback).
    """
    _validate_analysis_input(analysis_result)

    if target_savings is not None and float(target_savings) < 0:
        raise ValueError("target_savings cannot be negative.")

    if use_llm is None:
        use_llm = _env_bool("BUDGETPILOT_USE_LLM", default=False)
    if llm_model is None:
        llm_model = os.getenv("BUDGETPILOT_LLM_MODEL", "llama3.2:latest")
    if ollama_url is None:
        ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

    essentials = (
        {str(c).strip().lower() for c in essential_categories}
        if essential_categories is not None
        else set(DEFAULT_ESSENTIAL_CATEGORIES)
    )

    total_spent = _to_native_float(analysis_result.get("total_spent", 0.0))
    total_budget_raw = analysis_result.get("total_budget")
    total_budget = _to_native_float(total_budget_raw) if total_budget_raw is not None else None
    budget_comparison = analysis_result.get("budget_comparison", {})
    anomalies = analysis_result.get("anomalies", [])

    # Group anomaly amounts per category so one-off spikes are separated from recurring spend
    anomaly_spend_by_cat: Dict[str, float] = {}
    for anom in anomalies:
        cat = str(anom.get("category", "Other"))
        anomaly_spend_by_cat[cat] = _to_native_float(
            anomaly_spend_by_cat.get(cat, 0.0) + float(anom.get("amount", 0.0))
        )

    category_plans: Dict[str, Dict[str, Any]] = {}
    recommended_budgets: Dict[str, float] = {}
    reducible_categories: List[str] = []

    for cat, info in budget_comparison.items():
        spent = _to_native_float(info.get("spent", 0.0))
        cur_budget_raw = info.get("budget")
        cur_budget = _to_native_float(cur_budget_raw) if cur_budget_raw is not None else None
        status = str(info.get("status", "safe"))
        is_essential = cat.strip().lower() in essentials

        anom_spent = min(spent, anomaly_spend_by_cat.get(cat, 0.0))
        recurring_spent = _to_native_float(max(0.0, spent - anom_spent))

        if status == "exceeded" and cur_budget is not None:
            # Target bringing spending back within the defined budget
            rec_budget = cur_budget
            action = "eliminate_anomaly" if (anom_spent > 0 and recurring_spent <= cur_budget) else "cut_excess"
            priority = "high"

        elif status == "warning" and cur_budget is not None:
            if not is_essential and recurring_spent > 0:
                rec_budget = _to_native_float(min(cur_budget, recurring_spent * (1.0 - warning_trim_rate)))
                action = "trim_warning"
                priority = "medium"
            else:
                rec_budget = cur_budget
                action = "maintain"
                priority = "low"

        elif status == "unbudgeted":
            if spent > 0:
                base = recurring_spent if recurring_spent > 0 else spent
                trim = 0.0 if is_essential else unbudgeted_trim_rate
                rec_budget = _to_native_float(base * (1.0 - trim))
                action = "set_budget_cap"
                priority = "medium" if not is_essential else "low"
            else:
                rec_budget = 0.0
                action = "maintain"
                priority = "low"

        else:  # status == "safe"
            if cur_budget is not None:
                if anom_spent > 0 and spent > 0:
                    rec_budget = cur_budget
                    action = "eliminate_anomaly"
                    priority = "medium"
                elif (
                    not is_essential
                    and spent > 0
                    and target_savings is not None
                    and float(target_savings) > 0
                ):
                    rec_budget = _to_native_float(spent * (1.0 - safe_discretionary_trim_rate))
                    action = "optimize_discretionary"
                    priority = "low"
                else:
                    rec_budget = cur_budget
                    action = "maintain"
                    priority = "low"
            else:
                rec_budget = _to_native_float(spent)
                action = "maintain"
                priority = "low"

        suggested_savings = _to_native_float(max(0.0, spent - rec_budget))
        reduction_pct = _to_native_float((suggested_savings / spent) * 100, decimals=1) if spent > 0 else 0.0

        if suggested_savings > 0:
            reducible_categories.append(cat)

        recommended_budgets[cat] = rec_budget
        category_plans[cat] = {
            "category": cat,
            "is_essential": is_essential,
            "current_status": status,
            "current_budget": cur_budget,
            "current_spent": spent,
            "recurring_spent": recurring_spent,
            "anomaly_spent": _to_native_float(anom_spent),
            "recommended_budget": rec_budget,
            "suggested_savings": suggested_savings,
            "reduction_pct": reduction_pct,
            "action": action,
            "priority": priority,
        }

    # Sort reducible categories by highest savings impact
    reducible_categories.sort(key=lambda c: category_plans[c]["suggested_savings"], reverse=True)

    total_potential_savings = _to_native_float(
        sum(plan["suggested_savings"] for plan in category_plans.values())
    )
    projected_total_spent = _to_native_float(max(0.0, total_spent - total_potential_savings))
    total_recommended_budget = _to_native_float(sum(recommended_budgets.values()))
    savings_rate_pct = (
        _to_native_float((total_potential_savings / total_spent) * 100, decimals=1)
        if total_spent > 0
        else 0.0
    )

    clean_target = _to_native_float(target_savings) if target_savings is not None else None
    target_met = (total_potential_savings >= clean_target) if clean_target is not None else None
    savings_gap = (
        _to_native_float(max(0.0, clean_target - total_potential_savings))
        if clean_target is not None
        else None
    )

    # Generate narrative advice (LLM if enabled & reachable, otherwise deterministic fallback)
    llm_used = False
    llm_status = "disabled"
    advice: Optional[Dict[str, Any]] = None

    if use_llm and total_spent > 0:
        llm_payload = {
            "total_spent": total_spent,
            "total_budget": total_budget,
            "total_potential_savings": total_potential_savings,
            "projected_total_spent": projected_total_spent,
            "target_savings": clean_target,
            "target_met": target_met,
            "top_adjustments": [category_plans[c] for c in reducible_categories[:5]],
            "anomalies_count": len(anomalies),
        }
        try:
            advice = _call_llm_for_advice(
                llm_payload,
                llm=llm,
                model=llm_model,
                base_url=ollama_url,
            )
            llm_used = True
            llm_status = "success"
        except Exception:
            llm_used = False
            llm_status = "fallback"

    if advice is None:
        advice = _build_deterministic_advice(
            total_spent=total_spent,
            total_budget=total_budget,
            total_potential_savings=total_potential_savings,
            projected_total_spent=projected_total_spent,
            category_plans=category_plans,
            anomalies=anomalies,
            target_savings=clean_target,
            target_met=target_met,
        )

    return {
        "total_current_spent": total_spent,
        "total_current_budget": total_budget,
        "total_recommended_budget": total_recommended_budget,
        "total_potential_savings": total_potential_savings,
        "projected_total_spent": projected_total_spent,
        "savings_rate_pct": savings_rate_pct,
        "target_savings": clean_target,
        "target_met": target_met,
        "savings_gap": savings_gap,
        "reducible_categories": reducible_categories,
        "recommended_budgets": recommended_budgets,
        "category_plans": category_plans,
        "executive_summary": advice["executive_summary"],
        "recommendations": advice["recommendations"],
        "llm_used": llm_used,
        "llm_status": llm_status,
    }


def recommend_pipeline_result(
    pipeline_result: Dict[str, Any],
    target_savings: Optional[float] = None,
    essential_categories: Optional[Sequence[str]] = None,
    warning_trim_rate: float = 0.10,
    unbudgeted_trim_rate: float = 0.10,
    safe_discretionary_trim_rate: float = 0.10,
    use_llm: Optional[bool] = None,
    llm: Any = None,
    llm_model: Optional[str] = None,
    ollama_url: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Pipeline wrapper compatible with ingestion -> categorization -> analysis.
    Reads pipeline_result['analysis'] and attaches pipeline_result['saving_plan'].
    """
    if not isinstance(pipeline_result, dict):
        raise TypeError("Expected 'pipeline_result' to be a dictionary.")

    analysis_result = pipeline_result.get("analysis")
    if analysis_result is None:
        raise ValueError("pipeline_result must contain 'analysis' from the analysis stage.")

    plan = generate_saving_plan(
        analysis_result=analysis_result,
        target_savings=target_savings,
        essential_categories=essential_categories,
        warning_trim_rate=warning_trim_rate,
        unbudgeted_trim_rate=unbudgeted_trim_rate,
        safe_discretionary_trim_rate=safe_discretionary_trim_rate,
        use_llm=use_llm,
        llm=llm,
        llm_model=llm_model,
        ollama_url=ollama_url,
    )

    output = dict(pipeline_result)
    output["saving_plan"] = plan
    return output