import pandas as pd
import os

def load_transactions(file_path):

    file_extension = os.path.splitext(file_path)[1].lower()

    if file_extension not in ['.csv', '.xlsx']:
        raise ValueError("Unsupported file format.")

    if not os.path.exists(file_path):
        raise FileNotFoundError("File not found")

    if file_extension == '.csv':
        df = pd.read_csv(file_path)

    elif file_extension == '.xlsx':
        df = pd.read_excel(file_path)

    if df.empty:
        raise ValueError("The file is empty.")

    df = normalize_columns(df)

    validate_columns(df)
    
    return df

def validate_columns(df):

    required_columns=["date","description","amount"]

    missing_columns = [col for col in required_columns if col not in df.columns]

    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    return True
def normalize_columns(df):

    df=df.copy()

    df.columns = df.columns.str.strip().str.lower()

    column_mapping ={
        "transaction date":"date",
        "details":"description",
        "expense":"amount"
    }

    df=df.rename(columns = column_mapping)

    if df.columns.duplicated().any():
        raise ValueError("Duplicate column names found after normalization.")

    return df

def clean_transactions(df):

    df=df.copy()

    df["date"] = pd.to_datetime(df["date"],format="%Y-%m-%d",errors="coerce")

    df["description"] = (df["description"].astype("string").str.strip())

    df["amount"] = pd.to_numeric(df["amount"],errors="coerce")

    df["error_reason"] = ""

    df.loc[df["date"].isna(),"error_reason"] += "Invalid date; "
    df.loc[df["description"].isna() | df["description"].eq(""),"error_reason"] += "Missing description; "
    df.loc[df["amount"].isna(),"error_reason"] += "Invalid amount; "
    df.loc[df["amount"].notna() & (df["amount"] <= 0),"error_reason"] += "Non-positive amount; "



    invalid_rows =df[df["error_reason"] != ""].copy()

    valid_rows = df[df["error_reason"] == ""].drop(columns=["error_reason"]).copy()
    
    return valid_rows, invalid_rows

def detect_duplicates(df):

    df=df.copy()

    duplicates = df[df.duplicated(subset=["date","description","amount"],keep=False)]

    return duplicates

def process_transactions(file_path):

    df = load_transactions(file_path)

    valid_rows, invalid_rows = clean_transactions(df)

    duplicates = detect_duplicates(valid_rows)

    return {
        "valid_transactions": valid_rows,
        "invalid_transactions": invalid_rows,
        "duplicates": duplicates
    }
