import math
import os
import json
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

REQUIRED_ANALYSIS_COLUMNS = ["date", "description", "amount", "category"]


def _to_native_float(value: Any, decimals: int = 2) -> float:
    """Convert numpy/pandas numeric types to clean native Python float."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return 0.0
    return round(float(value), decimals)


def _format_date(value: Any) -> str:
    """Safely serialize Timestamp/datetime/string date into YYYY-MM-DD."""
    if pd.isna(value):
        return ""
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d")
    parsed = pd.to_datetime(value, errors="coerce")
    if pd.notna(parsed):
        return parsed.strftime("%Y-%m-%d")
    return str(value)


def _validate_inputs(df: pd.DataFrame, budgets: Optional[Dict[str, float]]) -> None:
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected 'df' to be a pandas DataFrame.")

    missing_cols = [col for col in REQUIRED_ANALYSIS_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns for analysis: {missing_cols}")

    if budgets is not None:
        if not isinstance(budgets, dict):
            raise TypeError("Expected 'budgets' to be a dictionary mapping category -> amount.")
        for cat, limit in budgets.items():
            if limit is None or float(limit) < 0:
                raise ValueError(f"Invalid budget amount for category '{cat}': {limit}")


def _empty_analysis_result(budgets: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
    """Return a clean, consistent structure when there are zero valid transactions."""
    clean_budgets = {str(k): _to_native_float(v) for k, v in (budgets or {}).items()}
    budget_comparison = {}
    for cat, limit in clean_budgets.items():
        budget_comparison[cat] = {
            "budget": limit,
            "spent": 0.0,
            "remaining": limit,
            "exceeded_amount": 0.0,
            "utilization_pct": 0.0,
            "status": "safe",
        }

    total_budget = _to_native_float(sum(clean_budgets.values())) if clean_budgets else None
    return {
        "total_spent": 0.0,
        "transaction_count": 0,
        "total_budget": total_budget,
        "total_remaining": total_budget,
        "overall_utilization_pct": 0.0 if total_budget else None,
        "spent_by_category": {},
        "transaction_count_by_category": {},
        "category_share_pct": {},
        "budget_comparison": budget_comparison,
        "exceeded_categories": [],
        "warning_categories": [],
        "unbudgeted_categories": [],
        "anomalies": [],
        "top_expenses": [],
        "data_quality": {
            "needs_review_count": 0,
            "unclassified_count": 0,
            "unclassified_spend": 0.0,
        },
        "alerts": [],
        "has_anomalies": False,
        "has_budget_exceeded": False,
    }


def detect_anomalies(
    df: pd.DataFrame,
    budgets: Optional[Dict[str, float]] = None,
    iqr_multiplier: float = 1.5,
    z_threshold: float = 2.0,
    min_category_samples: int = 4,
    budget_spike_ratio: float = 0.5,
) -> List[Dict[str, Any]]:
    """
    Detect unusual spending per category using a hybrid statistical approach:
    1. Categories with >= min_category_samples: IQR upper fence + Z-score verification.
    2. Categories with < min_category_samples: single-transaction budget spike check
       (if a budget is set) or global Z-score fallback.
    """
    if df.empty:
        return []

    budgets = budgets or {}
    anomalies: List[Dict[str, Any]] = []

    global_mean = float(df["amount"].mean())
    global_std = float(df["amount"].std(ddof=1)) if len(df) > 1 else 0.0

    for category, group in df.groupby("category", dropna=False):
        cat_name = str(category) if pd.notna(category) else "Other"
        amounts = group["amount"].astype(float)
        n = len(amounts)
        cat_mean = float(amounts.mean())
        cat_std = float(amounts.std(ddof=1)) if n > 1 else 0.0

        if n >= min_category_samples:
            q1 = float(amounts.quantile(0.25))
            q3 = float(amounts.quantile(0.75))
            iqr = q3 - q1
            upper_fence = q3 + (iqr_multiplier * iqr)

            for _, row in group.iterrows():
                amt = float(row["amount"])
                z_score = ((amt - cat_mean) / cat_std) if cat_std > 0 else 0.0

                # Handle IQR == 0 (identical baseline values) safely via Z-score
                if iqr > 0:
                    is_anomaly = amt > upper_fence
                    method = "iqr"
                else:
                    effective_z_threshold = min(z_threshold, 0.85 * (n - 1) / math.sqrt(n))
                    is_anomaly = (
                        (amt > upper_fence)
                        and (z_score >= effective_z_threshold)
                        and (amt >= q3 * 2.0)
                    )
                    method = "zscore"

                if is_anomaly:
                    ratio = round(amt / cat_mean, 1) if cat_mean > 0 else 0.0
                    severity = "high" if (z_score >= 3.0 or amt > upper_fence * 1.5) else "medium"
                    reason = (
                        f"Amount ({amt:.2f}) is {ratio}x the '{cat_name}' average ({cat_mean:.2f}) "
                        f"and exceeds the normal upper threshold ({upper_fence:.2f})."
                    )
                    anomalies.append(
                        {
                            "date": _format_date(row["date"]),
                            "description": str(row["description"]),
                            "amount": _to_native_float(amt),
                            "category": cat_name,
                            "category_mean": _to_native_float(cat_mean),
                            "upper_threshold": _to_native_float(upper_fence),
                            "z_score": _to_native_float(z_score),
                            "severity": severity,
                            "detection_method": method,
                            "reason": reason,
                        }
                    )
        else:
            # Small sample fallback: check if a single transaction consumes >= 50% of category budget
            cat_budget = budgets.get(cat_name)
            for _, row in group.iterrows():
                amt = float(row["amount"])
                global_z = ((amt - global_mean) / global_std) if global_std > 0 else 0.0

                if cat_budget is not None and float(cat_budget) > 0:
                    share_of_budget = amt / float(cat_budget)
                    if share_of_budget >= budget_spike_ratio and amt > float(cat_budget) * 0.5:
                        pct = round(share_of_budget * 100, 1)
                        anomalies.append(
                            {
                                "date": _format_date(row["date"]),
                                "description": str(row["description"]),
                                "amount": _to_native_float(amt),
                                "category": cat_name,
                                "category_mean": _to_native_float(cat_mean),
                                "upper_threshold": _to_native_float(float(cat_budget) * budget_spike_ratio),
                                "z_score": _to_native_float(global_z),
                                "severity": "high" if share_of_budget >= 0.8 else "medium",
                                "detection_method": "budget_spike",
                                "reason": (
                                    f"Single transaction ({amt:.2f}) consumed {pct}% of the entire "
                                    f"'{cat_name}' budget ({float(cat_budget):.2f})."
                                ),
                            }
                        )
                elif len(df) >= min_category_samples and global_z >= (z_threshold + 0.5):
                    global_threshold = global_mean + (z_threshold + 0.5) * global_std
                    anomalies.append(
                        {
                            "date": _format_date(row["date"]),
                            "description": str(row["description"]),
                            "amount": _to_native_float(amt),
                            "category": cat_name,
                            "category_mean": _to_native_float(cat_mean),
                            "upper_threshold": _to_native_float(global_threshold),
                            "z_score": _to_native_float(global_z),
                            "severity": "medium",
                            "detection_method": "global_zscore",
                            "reason": (
                                f"Amount ({amt:.2f}) in '{cat_name}' is unusually high compared to "
                                f"overall spending (global Z-score: {global_z:.2f})."
                            ),
                        }
                    )

    anomalies.sort(key=lambda item: item["amount"], reverse=True)
    return anomalies

def load_canonical_categories(categories_path: str = "categories.json") -> List[str]:
    """Load official category names from categories.json to keep Form, Categorization, and Analysis aligned."""
    if not categories_path or not os.path.exists(categories_path):
        return []
    with open(categories_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return list(data.keys()) if isinstance(data, dict) else []


def build_budget_template(categories_path: str = "categories.json", default_limit: float = 0.0) -> Dict[str, float]:
    """Generate a clean budget dictionary template for the UI/Form based on categories.json."""
    return {cat: float(default_limit) for cat in load_canonical_categories(categories_path)}


def _normalize_budget_keys(
    budgets: Optional[Dict[str, float]],
    known_categories: List[str],
) -> Dict[str, float]:
    """
    Match user-provided budget keys (e.g. 'food ') to canonical category names (e.g. 'Food')
    case-insensitively so Form inputs never mismatch categorization outputs.
    """
    if not budgets:
        return {}

    canonical_lookup = {cat.strip().lower(): cat.strip() for cat in known_categories if cat}
    normalized: Dict[str, float] = {}

    for raw_cat, limit in budgets.items():
        clean_key = str(raw_cat).strip()
        matched_cat = canonical_lookup.get(clean_key.lower(), clean_key)
        normalized[matched_cat] = _to_native_float(normalized.get(matched_cat, 0.0) + float(limit))

    return normalized

def analyze_transactions(
    df: pd.DataFrame,
    budgets: Optional[Dict[str, float]] = None,
    warning_threshold: float = 0.8,
    iqr_multiplier: float = 1.5,
    z_threshold: float = 2.0,
) -> Dict[str, Any]:
    """
    Perform complete expense aggregation, budget comparison, and anomaly detection
    on a categorized transactions DataFrame.
    """
    _validate_inputs(df, budgets)

    if df.empty:
        return _empty_analysis_result(budgets)

    work_df = df.copy()
    work_df["amount"] = pd.to_numeric(work_df["amount"], errors="raise").astype(float)
    work_df["category"] = work_df["category"].fillna("Other").astype(str).str.strip()
    work_df.loc[work_df["category"] == "", "category"] = "Other"

    total_spent = _to_native_float(work_df["amount"].sum())
    transaction_count = int(len(work_df))

    # Category aggregations sorted from highest spend to lowest
    cat_sums = work_df.groupby("category")["amount"].sum().sort_values(ascending=False)
    cat_counts = work_df.groupby("category")["amount"].count()

    spent_by_category = {str(cat): _to_native_float(val) for cat, val in cat_sums.items()}
    transaction_count_by_category = {str(cat): int(cat_counts[cat]) for cat in cat_sums.index}
    category_share_pct = {
        str(cat): _to_native_float((val / total_spent) * 100) if total_spent > 0 else 0.0
        for cat, val in cat_sums.items()
    }

    # Budget comparison
    known_cats = list(spent_by_category.keys())
    clean_budgets = _normalize_budget_keys(budgets, known_categories=known_cats)
    all_categories = list(dict.fromkeys(list(clean_budgets.keys()) + list(spent_by_category.keys())))

    budget_comparison: Dict[str, Dict[str, Any]] = {}
    exceeded_categories: List[str] = []
    warning_categories: List[str] = []
    unbudgeted_categories: List[str] = []

    for cat in all_categories:
        spent = spent_by_category.get(cat, 0.0)
        if cat in clean_budgets:
            limit = clean_budgets[cat]
            remaining = _to_native_float(limit - spent)
            exceeded_amt = _to_native_float(max(0.0, spent - limit))
            if limit > 0:
                util_pct = _to_native_float((spent / limit) * 100)
            else:
                util_pct = 100.0 if spent > 0 else 0.0

            if spent > limit:
                status = "exceeded"
                exceeded_categories.append(cat)
            elif limit > 0 and (spent / limit) >= warning_threshold:
                status = "warning"
                warning_categories.append(cat)
            else:
                status = "safe"

            budget_comparison[cat] = {
                "budget": limit,
                "spent": spent,
                "remaining": remaining,
                "exceeded_amount": exceeded_amt,
                "utilization_pct": util_pct,
                "status": status,
            }
        else:
            unbudgeted_categories.append(cat)
            budget_comparison[cat] = {
                "budget": None,
                "spent": spent,
                "remaining": None,
                "exceeded_amount": 0.0,
                "utilization_pct": None,
                "status": "unbudgeted",
            }

    # Sort exceeded categories by exceeded amount descending
    exceeded_categories.sort(
        key=lambda c: budget_comparison[c]["exceeded_amount"],
        reverse=True,
    )

    total_budget = _to_native_float(sum(clean_budgets.values())) if clean_budgets else None
    total_remaining = _to_native_float(total_budget - total_spent) if total_budget is not None else None
    overall_utilization_pct = (
        _to_native_float((total_spent / total_budget) * 100)
        if total_budget is not None and total_budget > 0
        else None
    )

    # Anomaly detection
    anomalies = detect_anomalies(
        work_df,
        budgets=clean_budgets,
        iqr_multiplier=iqr_multiplier,
        z_threshold=z_threshold,
    )

    # Top 5 individual expenses
    top_df = work_df.sort_values(by="amount", ascending=False).head(5)
    top_expenses = [
        {
            "date": _format_date(row["date"]),
            "description": str(row["description"]),
            "amount": _to_native_float(row["amount"]),
            "category": str(row["category"]),
        }
        for _, row in top_df.iterrows()
    ]

    # Data quality signals from Person 2's columns (if present)
    needs_review_count = (
        int(work_df["needs_review"].fillna(False).astype(bool).sum())
        if "needs_review" in work_df.columns
        else 0
    )
    unclassified_mask = work_df["category"] == "Other"
    unclassified_count = int(unclassified_mask.sum())
    unclassified_spend = _to_native_float(work_df.loc[unclassified_mask, "amount"].sum())

    # Consolidated human-readable alerts for reporting & LangGraph conditional routing
    alerts: List[Dict[str, str]] = []
    for cat in exceeded_categories:
        info = budget_comparison[cat]
        alerts.append(
            {
                "type": "budget_exceeded",
                "category": cat,
                "message": (
                    f"Budget exceeded for '{cat}': spent {info['spent']:.2f} "
                    f"out of {info['budget']:.2f} ({info['utilization_pct']:.1f}%)."
                ),
            }
        )
    for cat in warning_categories:
        info = budget_comparison[cat]
        alerts.append(
            {
                "type": "budget_warning",
                "category": cat,
                "message": (
                    f"Approaching budget limit for '{cat}': {info['utilization_pct']:.1f}% used "
                    f"({info['spent']:.2f} / {info['budget']:.2f})."
                ),
            }
        )
    for anom in anomalies:
        alerts.append(
            {
                "type": "anomaly",
                "category": anom["category"],
                "message": anom["reason"],
            }
        )

    return {
        "total_spent": total_spent,
        "transaction_count": transaction_count,
        "total_budget": total_budget,
        "total_remaining": total_remaining,
        "overall_utilization_pct": overall_utilization_pct,
        "spent_by_category": spent_by_category,
        "transaction_count_by_category": transaction_count_by_category,
        "category_share_pct": category_share_pct,
        "budget_comparison": budget_comparison,
        "exceeded_categories": exceeded_categories,
        "warning_categories": warning_categories,
        "unbudgeted_categories": unbudgeted_categories,
        "anomalies": anomalies,
        "top_expenses": top_expenses,
        "data_quality": {
            "needs_review_count": needs_review_count,
            "unclassified_count": unclassified_count,
            "unclassified_spend": unclassified_spend,
        },
        "alerts": alerts,
        "has_anomalies": len(anomalies) > 0,
        "has_budget_exceeded": len(exceeded_categories) > 0,
    }


def analyze_pipeline_result(
    pipeline_result: Dict[str, Any],
    budgets: Optional[Dict[str, float]] = None,
    warning_threshold: float = 0.8,
    iqr_multiplier: float = 1.5,
    z_threshold: float = 2.0,
) -> Dict[str, Any]:
    """
    Pipeline wrapper compatible with ingestion.process_transactions()
    and categorization.categorize_pipeline_result().
    """
    if not isinstance(pipeline_result, dict):
        raise TypeError("Expected 'pipeline_result' to be a dictionary.")

    valid_df = pipeline_result.get("valid_transactions")
    if valid_df is None:
        raise ValueError("pipeline_result must contain 'valid_transactions'.")

    analysis_result = analyze_transactions(
        valid_df,
        budgets=budgets,
        warning_threshold=warning_threshold,
        iqr_multiplier=iqr_multiplier,
        z_threshold=z_threshold,
    )

    # Surface duplicate transaction count from ingestion stage if available
    duplicates_df = pipeline_result.get("duplicates")
    duplicate_rows_count = int(len(duplicates_df)) if isinstance(duplicates_df, pd.DataFrame) else 0
    analysis_result["data_quality"]["duplicate_rows_count"] = duplicate_rows_count

    output = dict(pipeline_result)
    output["analysis"] = analysis_result
    return output