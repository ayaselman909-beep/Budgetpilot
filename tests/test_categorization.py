import pandas as pd

from src.categorization import (
    categorize_transactions,
    categorize_pipeline_result,
    classify_description,
)


class FakeMessage:
    def __init__(self, content):
        self.content = content


class FakeLLM:
    def __init__(self, response):
        self.response = response
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1
        return FakeMessage(self.response)


def test_rule_based_category():
    result = classify_description("Uber trip")
    assert result["category"] == "Transportation"
    assert result["categorization_method"] == "rule"
    assert result["needs_review"] is False


def test_unknown_without_llm_is_other():
    df = pd.DataFrame({"description": ["Unknown merchant xyz"], "amount": [50]})
    result = categorize_transactions(df)
    assert result.loc[0, "category"] == "Other"
    assert bool(result.loc[0, "needs_review"]) is True


def test_llm_called_only_for_unmatched_rows():
    df = pd.DataFrame({"description": ["Uber trip", "Unrecognized merchant"]})
    fake = FakeLLM('{"category":"Travel","confidence":0.91,"reason":"Travel provider"}')
    result = categorize_transactions(df, use_llm=True, llm=fake)
    assert fake.calls == 1
    assert result.loc[0, "category"] == "Transportation"
    assert result.loc[1, "category"] == "Travel"
    assert result.loc[1, "categorization_method"] == "llm"


def test_llm_cannot_create_category():
    df = pd.DataFrame({"description": ["Unrecognized merchant"]})
    fake = FakeLLM('{"category":"Made Up Category","confidence":0.99}')
    result = categorize_transactions(df, use_llm=True, llm=fake)
    assert result.loc[0, "category"] == "Other"
    assert bool(result.loc[0, "needs_review"]) is True


def test_custom_category_allowed_in_llm_taxonomy():
    df = pd.DataFrame({"description": ["Unrecognized merchant"]})
    fake = FakeLLM('{"category":"Digital Services","confidence":0.88}')
    result = categorize_transactions(
        df,
        custom_rules={"Digital Services": ["icloud", "google one"]},
        use_llm=True,
        llm=fake,
    )
    assert result.loc[0, "category"] == "Digital Services"


def test_llm_error_does_not_break_pipeline():
    df = pd.DataFrame({"description": ["Unknown"]})

    class BrokenLLM:
        def invoke(self, messages):
            raise RuntimeError("network issue")

    result = categorize_transactions(df, use_llm=True, llm=BrokenLLM())
    assert result.loc[0, "category"] == "Other"
    assert result.loc[0, "categorization_method"] == "llm_error"


def test_person1_contract_preserved():
    valid = pd.DataFrame({"description": ["Uber"], "amount": [20]})
    invalid = pd.DataFrame({"description": [""]})
    duplicates = pd.DataFrame({"description": ["Uber"], "amount": [20]})
    result = categorize_pipeline_result({
        "valid_transactions": valid,
        "invalid_transactions": invalid,
        "duplicates": duplicates,
    })
    assert set(result) == {"valid_transactions", "invalid_transactions", "duplicates"}
    assert "category" in result["valid_transactions"].columns
    assert "category" in result["duplicates"].columns
    assert "category" not in result["invalid_transactions"].columns



def test_environment_config_defaults_to_rules(monkeypatch):
    from src import config
    monkeypatch.delenv("BUDGETPILOT_USE_LLM", raising=False)
    assert config.env_bool("BUDGETPILOT_USE_LLM", default=False) is False


def test_environment_config_accepts_true_values(monkeypatch):
    from src import config
    monkeypatch.setenv("BUDGETPILOT_USE_LLM", "true")
    assert config.env_bool("BUDGETPILOT_USE_LLM", default=False) is True


# ---------------------------------------------------------------------------
# Added tests: matching priority, Arabic, custom rules, Ollama safety nets
# ---------------------------------------------------------------------------
from src.categorization import OllamaUnavailableError


def test_longest_keyword_wins():
    assert classify_description("Uber Eats order")["category"] == "Dining Out"
    assert classify_description("School supplies")["category"] == "Family & Kids"
    assert classify_description("Metro Market")["category"] == "Groceries"
    assert classify_description("Metro ticket")["category"] == "Transportation"


def test_keyword_must_match_whole_word():
    assert classify_description("Business lunch")["category"] == "Other"


def test_arabic_keywords_and_spelling_variants():
    assert classify_description("كارفور")["category"] == "Groceries"
    assert classify_description("صيدلية النهضة")["category"] == "Healthcare"
    assert classify_description("صيدليه النهضه")["category"] == "Healthcare"
    assert classify_description("فاتورة كهرباء")["category"] == "Utilities"
    assert classify_description("دكتور بيطري")["category"] == "Pets"


def test_custom_rules_extend_default_category():
    rules = {"Groceries": ["bim"]}
    assert classify_description("Bim store", rules)["category"] == "Groceries"
    assert classify_description("Carrefour", rules)["category"] == "Groceries"


def test_confidence_thresholds():
    df = pd.DataFrame({"description": ["Unrecognized merchant"]})
    mid = categorize_transactions(
        df, use_llm=True, llm=FakeLLM('{"category":"Travel","confidence":0.7}')
    )
    assert mid.loc[0, "category"] == "Travel"
    assert bool(mid.loc[0, "needs_review"]) is True
    low = categorize_transactions(
        df, use_llm=True, llm=FakeLLM('{"category":"Travel","confidence":0.5}')
    )
    assert low.loc[0, "category"] == "Other"
    assert low.loc[0, "categorization_method"] == "llm_review"


def test_llm_not_called_when_disabled():
    df = pd.DataFrame({"description": ["Unrecognized merchant"]})
    fake = FakeLLM('{"category":"Travel","confidence":0.9}')
    result = categorize_transactions(df, use_llm=False, llm=fake)
    assert fake.calls == 0
    assert result.loc[0, "category"] == "Other"


def test_same_description_is_sent_to_llm_once():
    df = pd.DataFrame({"description": ["Mystery Shop", "mystery  shop", "Mystery Shop"]})
    fake = FakeLLM('{"category":"Shopping","confidence":0.9}')
    result = categorize_transactions(df, use_llm=True, llm=fake)
    assert fake.calls == 1
    assert list(result["category"]) == ["Shopping"] * 3


def test_unreachable_ollama_stops_retrying():
    class DownLLM:
        calls = 0

        def invoke(self, messages):
            DownLLM.calls += 1
            raise OllamaUnavailableError("not running")

    df = pd.DataFrame({"description": ["Mystery A", "Mystery B", "Mystery C"]})
    result = categorize_transactions(df, use_llm=True, llm=DownLLM())
    assert DownLLM.calls == 1
    assert set(result["categorization_method"]) == {"llm_unavailable"}
    assert set(result["category"]) == {"Other"}
    assert result["needs_review"].all()


def test_empty_dataframe_still_gets_category_columns():
    df = pd.DataFrame({"description": pd.Series([], dtype="string"), "amount": []})
    result = categorize_transactions(df)
    for column in ["category", "category_confidence", "matched_keyword",
                   "needs_review", "categorization_method"]:
        assert column in result.columns
    assert len(result) == 0