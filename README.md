<div align="center">

# 💸 BudgetPilot
### AI-Powered Personal Finance & Budget Planning Agent

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Orchestrated-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)](https://langchain-ai.github.io/langgraph/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Interactive_UI-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Pandas](https://img.shields.io/badge/Pandas-Data_Engine-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![Tests](https://img.shields.io/badge/Pytest-51_Passed-2EA44F?style=for-the-badge&logo=pytest&logoColor=white)](#-running-tests)

*Transform raw CSV & Excel expense sheets into categorized insights, anomaly alerts, and an actionable saving plan.*

---

[✨ Features](#-key-features) • [🏗️ Architecture](#️-workflow-architecture) • [📁 Structure](#-project-structure) • [🚀 Quickstart](#-quickstart--installation) • [💻 Usage](#-usage) • [👥 Team](#-team-architecture)

</div>

---

## ✨ Key Features

- 📥 **Smart Data Ingestion:** Automatically parses `.csv` and `.xlsx` files, normalizes column names, filters corrupted/negative records, and flags duplicate transactions.
- 🏷️ **Hybrid Categorization:** Classifies expenses into smart categories (`Food`, `Transport`, `Bills`, `Shopping`, etc.) using fast keyword rules with optional local LLM fallback (**Ollama**) and confidence scoring.
- 📊 **Budget Tracking & Anomaly Detection:** Compares actual spending against per-category limits (`SAFE`, `WARNING`, `EXCEEDED`) and detects unusual spending spikes using **IQR / Z-Score** statistical methods.
- 💡 **Actionable Saving Plan:** Protects essential categories (e.g., Bills, Rent, Healthcare), separates one-off anomalies from recurring habits, and calculates realistic category budgets with concrete recommendations.
- 🔀 **LangGraph State Orchestration:** Manages the entire 5-stage pipeline via a compiled `StateGraph` with **Conditional Routing** for automatic error handling.
- 🖥️ **Interactive Web Dashboard:** Full **Streamlit** interface featuring live transaction tables, dynamic budget controls, visual charts, and one-click **JSON Report Export**.

---

## 🏗️ Workflow Architecture

<div align="center">
  <img src="workflow_diagram.png" alt="BudgetPilot LangGraph Workflow" width="420"/>
</div>

---

## 📁 Project Structure

```text
Budgetpilot/
├── 📂 src/
│   ├── 📄 ingestion.py          # Stage 1: Data loading, cleaning & duplicate detection
│   ├── 📄 categorization.py     # Stage 2: Rule-based & LLM transaction classification
│   ├── 📄 analysis.py           # Stage 3: Budget comparison & statistical anomaly detection
│   ├── 📄 saving_plan.py        # Stage 4: Saving targets & smart budget recommendations
│   ├── 📄 config.py             # Environment & configuration helpers
│   └── 📂 workflow/             # Stage 5: LangGraph orchestration layer
│       ├── 📄 state.py          # TypedDict workflow state schema
│       ├── 📄 nodes.py          # Pipeline execution & error handling nodes
│       ├── 📄 routing.py        # Conditional graph routing logic
│       └── 📄 graph.py          # Compiled StateGraph builder
├── 📂 tests/                    # Automated test suite (51 passing tests)
│   ├── 📄 test_ingestion.py
│   ├── 📄 test_categorization.py
│   ├── 📄 test_analysis.py
│   ├── 📄 test_saving_plan.py
│   └── 📄 test_workflow.py
├── 📂 data/                     # Sample expense datasets
├── 🎨 app.py                    # Interactive Streamlit web dashboard
├── ⚙️ run_workflow.py           # Command-line workflow runner
├── 📋 categories.json           # Category keywords & rules configuration
├── 🖼️ workflow_diagram.png      # Auto-generated LangGraph visual diagram
└── 📦 requirements.txt          # Project dependencies
```

---

## 🚀 Quickstart & Installation

### 1. Clone the Repository
```bash
git clone <your-repository-url>
cd Budgetpilot
```

### 2. Create & Activate Virtual Environment
```powershell
# Windows (PowerShell)
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install Dependencies
```powershell
pip install -r requirements.txt
```

---

## 💻 Usage

### 🎨 Option A: Interactive Web Dashboard (Recommended)
Launch the Streamlit UI to upload expense files or enter transactions manually, customize category budgets, inspect charts, and export reports:
```powershell
streamlit run app.py
```

### ⌨️ Option B: Command-Line Execution
Execute the end-to-end LangGraph workflow directly from your terminal:
```powershell
python run_workflow.py
```

---

## 🧪 Running Tests

All 5 pipeline stages and conditional routing paths are verified with **51 automated tests**:
```powershell
python -m pytest -v
```

---

## 👥 Team Architecture

| Stage | Role | Responsibility | Module |
| :---: | :--- | :--- | :--- |
| **01** | **Data Engineer** | Data Ingestion, Schema Normalization & Validation | `src/ingestion.py` |
| **02** | **AI Classifier** | Rule-Based & LLM Transaction Categorization | `src/categorization.py` |
| **03** | **Data Analyst** | Budget Tracking & Statistical Anomaly Detection | `src/analysis.py` |
| **04** | **Financial Advisor** | Saving Plan Calculation & Actionable Recommendations | `src/saving_plan.py` |
| **05** | **System Architect** | LangGraph Orchestration, Conditional Routing & UI | `src/workflow/`, `app.py` |

---

<div align="center">
  <sub>Built with Python, Pandas, LangGraph & Streamlit • BudgetPilot 2026</sub>
</div>