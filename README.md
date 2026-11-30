# Budgetpilot
BudgetPilot is an AI-powered personal finance agent that analyzes expenses, categorizes transactions, detects unusual spending patterns, and helps users create personalized budgets. It provides smart saving recommendations based on actual spending data to support better financial decisions.

---

## Data Ingestion Module

This module is responsible for importing, validating, cleaning, and processing financial transactions from CSV and Excel files.

### Supported File Formats
- CSV (.csv)
- Excel (.xlsx)

### Required Columns

| Column | Description |
|---|---|
| date | Transaction date |
| description | Transaction description |
| amount | Transaction amount |

### Main Functions

- `load_transactions(file_path)`: Loads CSV or Excel files.
- `normalize_columns(df)`: Standardizes column names.
- `validate_columns(df)`: Checks required columns.
- `clean_transactions(df)`: Cleans data and separates valid and invalid rows.
- `detect_duplicates(df)`: Detects duplicate transactions without deleting them.
- `process_transactions(file_path)`: Runs the complete ingestion workflow.

### Output

The `process_transactions()` function returns:

- `valid_transactions`: Valid transaction records.
- `invalid_transactions`: Invalid transaction records.
- `duplicates`: Duplicate records found among valid transactions.

### Usage

```python
from src.ingestion import process_transactions

result = process_transactions("data/sample_transactions.csv")

valid_data = result["valid_transactions"]
invalid_data = result["invalid_transactions"]
duplicates = result["duplicates"]
```

### Run Tests

```bash
python -m pytest tests/ -v
```
