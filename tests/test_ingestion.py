import pandas as pd
import pytest

from src.ingestion import (load_transactions , validate_columns ,
clean_transactions, detect_duplicates, process_transactions, normalize_columns)



def test_valid_csv():

    df = load_transactions("data/sample_transactions.csv")

    assert list(df.columns) == ["date","description","amount"]

    assert len(df)==4

def test_valid_excel():

    df = load_transactions("data/sample_transactions.xlsx")

    assert list(df.columns) == ["date","description","amount"]

    assert len(df) == 4

def test_missing_column():

    df=pd.DataFrame({
        "date" : ["2026-11-01"],
        "description":["shopping"]
    })  

    with pytest.raises(ValueError):
        validate_columns(df)  

def test_clean_transactions():

    df=pd.DataFrame({
        "date":["2026-11-01","invalid_date","2026-11-03","2026-11-04"],
        "description":["Shopping","Uber","","Restaurant"],
        "amount":[1400,100,200,"invalid_amount"]
    })

    valid_rows , invalid_rows = clean_transactions(df)

    assert len(valid_rows) == 1
    assert len(invalid_rows) == 3

    assert valid_rows.iloc[0]["description"] == "Shopping"

def test_clean_transactions_converts_types():
    
    df=pd.DataFrame({
        "date":["2026-11-01"],
        "description":["Shopping"],
        "amount":["1400"]
    })

    valid_rows , invalid_rows = clean_transactions(df)

    assert len(valid_rows) == 1
    assert len(invalid_rows) == 0

    assert pd.api.types.is_datetime64_any_dtype(valid_rows["date"])
    assert pd.api.types.is_numeric_dtype(valid_rows["amount"])

    assert valid_rows.iloc[0]["description"] == "Shopping"
    assert valid_rows.iloc[0]["amount"] == 1400

def test_detect_duplicates():

    df=pd.DataFrame({
        "date":["2026-11-01","2026-11-02","2026-11-01"],
        "description":["Shopping","Uber","Shopping"],
        "amount":[1400,100,1400]
    })

    duplicates = detect_duplicates(df)

    assert len(duplicates) == 2
    assert len(df)== 3
        
def test_process_transactions():

    result = process_transactions("data/sample_transactions.csv")

    assert "valid_transactions" in result
    assert "invalid_transactions" in result
    assert "duplicates" in result

    assert len(result["valid_transactions"]) == 4
    assert len(result["invalid_transactions"]) == 0
    assert len(result["duplicates"]) == 0

def test_process_transactions_with_invalid_data():

    df=pd.DataFrame({
        "date":["2026-11-01","invalid_date"],
        "description":["Shopping","Uber"],
        "amount":[1400,100]
    })    
    valid_rows , invalid_rows = clean_transactions(df)
    assert len(valid_rows) == 1
    assert len(invalid_rows) == 1

def test_invalid_rows_have_error_reason():

    df=pd.DataFrame({
        "date":["invalid_date","2026-11-01"],
        "description":["Uber",""],
        "amount":[100,200]
    })    
    valid_rows , invalid_rows = clean_transactions(df)
    assert len(valid_rows) == 0
    assert len(invalid_rows) == 2

    assert "Invalid date" in invalid_rows.iloc[0]["error_reason"]
    assert "Missing description" in invalid_rows.iloc[1]["error_reason"]
def test_non_positive_amount_is_invalid():

    df=pd.DataFrame({
        "date":["2026-11-01","2026-11-02","2026-11-03"],
        "description":["Shopping","Refund","Restaurant"],
        "amount":[500,-500,0]
    })    
    valid_rows , invalid_rows = clean_transactions(df)
    assert len(valid_rows) == 1
    assert len(invalid_rows) == 2

    assert valid_rows.iloc[0]["amount"] == 500
    assert "Non-positive amount" in invalid_rows.iloc[0]["error_reason"]
    assert "Non-positive amount" in invalid_rows.iloc[1]["error_reason"]

def test_duplicate_column_names():

    df=pd.DataFrame(
        [["2026-11-01",
          "2026-11-02",
          "Shopping",
          1400
        ]],
        columns=[
            "Date",
            "date",
            "Description",
            "Amount"
        ]
    )    

    with pytest.raises(ValueError,match="Duplicate column names"):
        normalize_columns(df)

def test_unsupported_file_format():

    with pytest.raises(ValueError,match="Unsupported file format"):
        load_transactions("data/sample_transactions.txt")        

def test_invalid_amount_error_reason():

    df=pd.DataFrame({
        "date":["2026-11-01"],
        "description":["Shopping"],
        "amount":["invalid"]
    })    
    valid_rows , invalid_rows = clean_transactions(df)
    assert len(valid_rows) == 0
    assert len(invalid_rows) == 1

    assert "Invalid amount" in invalid_rows.iloc[0]["error_reason"]    