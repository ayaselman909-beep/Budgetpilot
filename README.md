# BudgetPilot — AI Personal Finance & Budget Planning Agent

BudgetPilot is a modular, multi-stage Python financial agent orchestrated with **LangGraph**. It ingests raw expense files (CSV/Excel), validates and cleans transactions, categorizes expenses using hybrid rule-based/LLM logic, analyzes spending against category budgets with statistical anomaly detection, and generates an actionable saving plan.

---

## Workflow Architecture

![BudgetPilot LangGraph Workflow](workflow_diagram.png)

### Pipeline Stages
1. **Data Ingestion & Validation (`src/ingestion.py`):** Reads `.csv` and `.xlsx` files, normalizes schemas (`date`, `description`, `amount`), filters invalid rows, and flags duplicate transactions.
2. **Transaction Categorization (`src/categorization.py`):** Classifies each transaction into predefined categories (`categories.json`) using keyword matching with optional local LLM fallback (Ollama) and confidence scores.
3. **Budget Analysis & Anomaly Detection (`src/analysis.py`):** Computes total and per-category spending, evaluates budget thresholds (`safe`, `warning`, `exceeded`), and detects spending outliers using IQR/Z-Score statistical methods.
4. **Saving Plan & Recommendations (`src/saving_plan.py`):** Protects essential categories, isolates one-off anomalies from recurring expenses, calculates recommended budgets, and generates concrete saving recommendations.
5. **Workflow Orchestration & UI (`src/workflow/`, `run_workflow.py`, `app.py`):** Connects all stages via a LangGraph `StateGraph` with conditional error routing, a CLI runner, and an interactive Streamlit dashboard.

---

## Project Structure

```text
Budgetpilot/
├── src/
│   ├── ingestion.py          # Stage 1: Data loading, cleaning & validation
│   ├── categorization.py     # Stage 2: Rule-based & LLM transaction classification
│   ├── analysis.py           # Stage 3: Budget tracking & anomaly detection
│   ├── saving_plan.py        # Stage 4: Saving calculations & recommendations
│   ├── config.py             # Configuration & environment helpers
│   └── workflow/             # Stage 5: LangGraph orchestration
│       ├── state.py          # TypedDict workflow state
│       ├── nodes.py          # Pipeline execution nodes
│       ├── routing.py        # Conditional routing logic
│       └── graph.py          # Compiled StateGraph definition
├── tests/                    # Automated unit & integration test suite (51 tests)
├── data/                     # Sample expense datasets
├── app.py                    # Interactive Streamlit web dashboard
├── run_workflow.py           # CLI workflow entry point
├── categories.json           # Category keywords & rules configuration
├── workflow_diagram.png      # Auto-generated LangGraph diagram
└── requirements.txt          # Project dependencies


Quickstart & Installation
Clone the repository and navigate to the project folder:

Bash
git clone <your-repo-url>
cd Budgetpilot
Create and activate a virtual environment:

PowerShell
python -m venv .venv
.venv\Scripts\activate
Install dependencies:

PowerShell
pip install -r requirements.txt

Usage
Option A: Interactive Web Dashboard (Streamlit)
Launch the full visual dashboard to upload expense files or enter transactions manually, adjust category budgets, view charts, and export reports:

PowerShell
streamlit run app.py
Option B: Command-Line Execution
Run the end-to-end LangGraph workflow directly from the terminal:

PowerShell
python run_workflow.py
Running Tests
Run the full automated test suite covering ingestion, categorization, analysis, saving plans, and end-to-end workflow routing:

PowerShell
python -m pytest -v

