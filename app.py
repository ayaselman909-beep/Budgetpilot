import json
import os
import tempfile
from datetime import date

import pandas as pd
import streamlit as st

from run_workflow import run_budgetpilot
from src.analysis import build_budget_template

st.set_page_config(
    page_title="BudgetPilot — AI Personal Finance Agent",
    layout="wide",
)

st.title("BudgetPilot — AI Personal Finance Agent")
st.caption(
    "Upload your expense file or enter transactions manually to classify spending, "
    "detect anomalies, and generate an actionable saving plan."
)

# --- Sidebar: Budget Configuration & Target Savings ---
with st.sidebar:
    st.header("1. Budget Settings")
    template = build_budget_template("categories.json", default_limit=1000.0)
    budgets = {}
    for cat, default_val in template.items():
        val = st.number_input(
            f"{cat} Budget",
            min_value=0.0,
            value=float(default_val),
            step=100.0,
            key=f"budget_{cat}",
        )
        if val > 0:
            budgets[cat] = val

    st.divider()
    target_savings = st.number_input(
        "Target Savings Goal (Optional)",
        min_value=0.0,
        value=0.0,
        step=100.0,
    )

# --- Main Area: Input Selection ---
st.header("2. Provide Your Expenses")
input_mode = st.radio(
    "Input method:",
    ["Upload CSV / Excel File", "Enter Transactions Manually"],
    horizontal=True,
)

uploaded_file = None
manual_df = None

if input_mode == "Upload CSV / Excel File":
    uploaded_file = st.file_uploader(
        "Upload your transactions file (.csv or .xlsx)",
        type=["csv", "xlsx"],
    )
else:
    st.write("Add or edit your transactions directly in the table:")
    starter_df = pd.DataFrame(
        [
            {"date": str(date.today()), "description": "Supermarket groceries", "amount": 350.0},
            {"date": str(date.today()), "description": "Uber ride", "amount": 85.0},
        ]
    )
    manual_df = st.data_editor(starter_df, num_rows="dynamic", use_container_width=True)

# --- Run Workflow ---
if st.button("Run BudgetPilot Analysis", type="primary"):
    tmp_path = None
    try:
        if input_mode == "Upload CSV / Excel File":
            if uploaded_file is None:
                st.warning("Please upload a CSV or Excel file first.")
                st.stop()
            suffix = os.path.splitext(uploaded_file.name)[1]
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uploaded_file.getvalue())
                tmp_path = tmp.name
        else:
            if manual_df is None or manual_df.dropna(how="all").empty:
                st.warning("Please add at least one valid transaction.")
                st.stop()
            with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
                manual_df.dropna(how="all").to_csv(tmp.name, index=False)
                tmp_path = tmp.name

        result = run_budgetpilot(
            file_path=tmp_path,
            budgets=budgets or None,
            target_savings=target_savings if target_savings > 0 else None,
        )
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)

    if result.get("error"):
        st.error(f"Workflow Error: {result['error']}")
        st.stop()

    pipeline_results = result["pipeline_results"]
    analysis = pipeline_results["analysis"]
    saving_plan = pipeline_results["saving_plan"]
    valid_df = pipeline_results["valid_transactions"]

    # --- Section 3: KPI Metrics ---
    st.divider()
    st.header("3. Financial Overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Spent", f"{analysis['total_spent']:,.2f}")
    c2.metric(
        "Total Budget",
        f"{analysis['total_budget']:,.2f}" if analysis["total_budget"] is not None else "N/A",
    )
    c3.metric("Potential Savings", f"{saving_plan['total_potential_savings']:,.2f}")
    c4.metric("Projected Spending", f"{saving_plan['projected_total_spent']:,.2f}")

    # --- Urgent Alerts ---
    alerts = analysis.get("alerts", [])
    if alerts:
        st.subheader("Alerts & Anomalies Detected")
        for alert in alerts:
            if alert["type"] == "budget_exceeded":
                st.error(alert["message"])
            elif alert["type"] == "anomaly":
                st.warning(alert["message"])
            else:
                st.info(alert["message"])

    # --- Charts & Budget Comparison Table ---
    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Spending by Category")
        if analysis["spent_by_category"]:
            chart_df = pd.DataFrame(
                {
                    "Category": list(analysis["spent_by_category"].keys()),
                    "Spent": list(analysis["spent_by_category"].values()),
                }
            ).set_index("Category")
            st.bar_chart(chart_df)

    with col_right:
        st.subheader("Budget vs. Actual")
        comp_rows = []
        for cat, info in analysis["budget_comparison"].items():
            comp_rows.append(
                {
                    "Category": cat,
                    "Budget": info["budget"],
                    "Spent": info["spent"],
                    "Remaining": info["remaining"],
                    "Status": info["status"].upper(),
                }
            )
        st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

    # --- Saving Plan & Recommendations ---
    st.subheader("Actionable Saving Plan")
    st.info(saving_plan["executive_summary"])
    for idx, rec in enumerate(saving_plan["recommendations"], start=1):
        st.write(f"**{idx}.** {rec}")

    # --- Export Report Button (Bonus Step) ---
    export_payload = {
        "analysis": analysis,
        "saving_plan": saving_plan,
    }
    st.download_button(
        label="Download Full Report (JSON)",
        data=json.dumps(export_payload, indent=2, ensure_ascii=False),
        file_name="budgetpilot_report.json",
        mime="application/json",
    )

    with st.expander("View Categorized Transactions"):
        st.dataframe(valid_df, use_container_width=True, hide_index=True)