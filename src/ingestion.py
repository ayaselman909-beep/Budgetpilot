import os
import pandas as pd

REQUIRED_COLUMNS = ["date", "description", "amount"]

def load_transactions(file_path):
    file_extension = os.path.splitext(file_path)[1].lower()

    if file_extension not in [".csv", ".xlsx"]:
        raise ValueError("Unsupported file format.")

    if not os.path.exists(file_path):
        raise FileNotFoundError("File not found")

    if file_extension == ".csv":
        try:
            df = pd.read_csv(file_path, encoding="utf-8-sig")
        except UnicodeDecodeError:
            df = pd.read_csv(file_path, encoding="cp1256")
    elif file_extension == ".xlsx":
        df = pd.read_excel(file_path)

    if df.empty:
        raise ValueError("The file is empty.")

    df = normalize_columns(df)
    validate_columns(df)
    return df

def validate_columns(df):
    missing_columns = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")
    return True

def normalize_columns(df):
    df = df.copy()
    df.columns = df.columns.astype(str).str.strip().str.lower()

    column_mapping = {
        "transaction date": "date",
        "details": "description",
        "expense": "amount",
    }

    df = df.rename(columns=column_mapping)

    if df.columns.duplicated().any():
        raise ValueError("Duplicate column names found after normalization.")

    return df

def _parse_dates(series):
    if pd.api.types.is_datetime64_any_dtype(series):
        return series.dt.normalize()

    text = series.astype("string").str.strip()
    parsed = pd.to_datetime(text, format="%Y-%m-%d", errors="coerce")
    for fmt in ("%d/%m/%Y", "%d-%m-%Y", "%Y/%m/%d", "%Y-%m-%d %H:%M:%S"):
        if not parsed.isna().any():
            break
        parsed = parsed.fillna(pd.to_datetime(text, format=fmt, errors="coerce"))
    return parsed.dt.normalize()

def _parse_amounts(series):
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")

    cleaned = (
        series.astype("string")
        .str.strip()
        .str.replace(",", "", regex=False)
        .str.replace(r"(?i)\b(egp|usd|sar|aed|le|l\.e\.)\b|ج\.م|جنيه", "", regex=True)
        .str.strip()
    )
    return pd.to_numeric(cleaned, errors="coerce")

def clean_transactions(df):
    df = df.copy()

    df["date"] = _parse_dates(df["date"])
    df["description"] = df["description"].astype("string").str.strip()
    df["amount"] = _parse_amounts(df["amount"])

    df["error_reason"] = ""
    df.loc[df["date"].isna(), "error_reason"] += "Invalid date; "
    df.loc[df["description"].isna() | df["description"].eq(""), "error_reason"] += "Missing description; "
    df.loc[df["amount"].isna(), "error_reason"] += "Invalid amount; "
    df.loc[df["amount"].notna() & (df["amount"] <= 0), "error_reason"] += "Non-positive amount; "

    invalid_rows = df[df["error_reason"] != ""].copy()
    valid_rows = df[df["error_reason"] == ""].drop(columns=["error_reason"]).copy()
    return valid_rows, invalid_rows

def detect_duplicates(df):
    df = df.copy()
    return df[df.duplicated(subset=["date", "description", "amount"], keep=False)]

def process_transactions(file_path):
    df = load_transactions(file_path)
    valid_rows, invalid_rows = clean_transactions(df)
    duplicates = detect_duplicates(valid_rows)
    return {
        "valid_transactions": valid_rows,
        "invalid_transactions": invalid_rows,
        "duplicates": duplicates,
    }