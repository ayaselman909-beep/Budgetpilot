import json
import os
import re
from urllib.request import Request, urlopen

import pandas as pd


class OllamaUnavailableError(RuntimeError):
    """Raised when Ollama is unreachable or not running."""


def _env_bool(name, default=False):
    val = os.getenv(name)
    if val is None:
        return default
    return str(val).strip().lower() in {"1", "true", "yes", "on"}


def _normalize_text(text):
    t = str(text or "").strip().lower()
    t = re.sub(r"[إأآا]", "ا", t)
    t = re.sub(r"ى", "ي", t)
    t = re.sub(r"ة", "ه", t)
    t = re.sub(r"\s+", " ", t)
    return t


def load_categories(path="categories.json"):
    if not path or not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, dict) else {}


def _merge_categories(categories_path="categories.json", custom_rules=None, base_categories=None):
    source = base_categories if base_categories is not None else load_categories(categories_path)
    base = {k: list(v) for k, v in source.items()}
    if custom_rules:
        for cat, kws in custom_rules.items():
            base.setdefault(cat, [])
            for kw in kws or []:
                if kw not in base[cat]:
                    base[cat].append(kw)
    return base


def classify_description(description, categories=None, categories_path="categories.json"):
    if categories is None:
        active_categories = load_categories(categories_path)
    else:
        base = load_categories(categories_path)
        active_categories = _merge_categories(custom_rules=categories, base_categories=base)

    norm_desc = _normalize_text(description)
    if not norm_desc:
        return {
            "category": "Other",
            "category_confidence": 0.0,
            "matched_keyword": None,
            "needs_review": True,
            "categorization_method": "unclassified",
        }

    candidates = []
    for category, keywords in active_categories.items():
        for kw in keywords or []:
            norm_kw = _normalize_text(kw)
            if not norm_kw:
                continue
            pattern = rf"(?<!\w){re.escape(norm_kw)}(?!\w)"
            if re.search(pattern, norm_desc):
                candidates.append((len(norm_kw), category, kw))

    if candidates:
        candidates.sort(key=lambda item: item[0], reverse=True)
        _, best_cat, best_kw = candidates[0]
        return {
            "category": best_cat,
            "category_confidence": 0.95,
            "matched_keyword": best_kw,
            "needs_review": False,
            "categorization_method": "rule",
        }

    return {
        "category": "Other",
        "category_confidence": 0.0,
        "matched_keyword": None,
        "needs_review": True,
        "categorization_method": "unclassified",
    }


def _call_llm_provider(description, allowed_categories, llm=None, model=None, base_url=None):
    prompt = (
        f"Classify this expense into one category from {allowed_categories}: {description}\n"
        'Return only JSON: {"category": "...", "confidence": 0.85}'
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
            "options": {"temperature": 0},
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
            raise OllamaUnavailableError("Ollama is unreachable") from exc
        raw_content = parsed.get("message", {}).get("content", "{}")

    data = json.loads(raw_content) if isinstance(raw_content, str) else raw_content
    category = data.get("category", "Other")
    confidence = max(0.0, min(1.0, float(data.get("confidence", 0.5))))

    if category not in allowed_categories:
        return {
            "category": "Other",
            "category_confidence": confidence,
            "matched_keyword": None,
            "needs_review": True,
            "categorization_method": "llm",
        }

    if confidence < 0.6:
        return {
            "category": "Other",
            "category_confidence": confidence,
            "matched_keyword": None,
            "needs_review": True,
            "categorization_method": "llm_review",
        }

    return {
        "category": category,
        "category_confidence": confidence,
        "matched_keyword": None,
        "needs_review": confidence < 0.8,
        "categorization_method": "llm",
    }


def categorize_transactions(
    df,
    categories_path="categories.json",
    custom_rules=None,
    use_llm=None,
    llm=None,
    llm_model=None,
    ollama_url=None,
):
    if "description" not in df.columns:
        raise ValueError("DataFrame must contain a 'description' column.")

    if use_llm is None:
        use_llm = _env_bool("BUDGETPILOT_USE_LLM", default=False)
    if llm_model is None:
        llm_model = os.getenv("BUDGETPILOT_LLM_MODEL", "llama3.2:latest")
    if ollama_url is None:
        ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

    categories = _merge_categories(categories_path=categories_path, custom_rules=custom_rules)
    allowed = list(categories.keys())

    out = df.copy()
    cache = {}
    llm_down = False
    rows = []

    for desc in out["description"]:
        rule_res = classify_description(desc, categories=categories, categories_path=None)
        if rule_res["categorization_method"] == "rule" or not use_llm:
            rows.append(rule_res)
            continue

        norm_key = _normalize_text(desc)
        if norm_key in cache:
            rows.append(dict(cache[norm_key]))
            continue

        if llm_down:
            res = {
                "category": "Other",
                "category_confidence": 0.0,
                "matched_keyword": None,
                "needs_review": True,
                "categorization_method": "llm_unavailable",
            }
            cache[norm_key] = res
            rows.append(dict(res))
            continue

        try:
            res = _call_llm_provider(
                desc,
                allowed_categories=allowed,
                llm=llm,
                model=llm_model,
                base_url=ollama_url,
            )
        except OllamaUnavailableError:
            llm_down = True
            res = {
                "category": "Other",
                "category_confidence": 0.0,
                "matched_keyword": None,
                "needs_review": True,
                "categorization_method": "llm_unavailable",
            }
        except Exception:
            res = {
                "category": "Other",
                "category_confidence": 0.0,
                "matched_keyword": None,
                "needs_review": True,
                "categorization_method": "llm_error",
            }

        cache[norm_key] = res
        rows.append(dict(res))

    result_cols = [
        "category",
        "category_confidence",
        "matched_keyword",
        "needs_review",
        "categorization_method",
    ]

    if not rows:
        for col in result_cols:
            out[col] = pd.Series(dtype="object")
        return out

    res_df = pd.DataFrame(rows, index=out.index)
    for col in result_cols:
        out[col] = res_df[col]
    return out


def categorize_pipeline_result(
    pipeline_result,
    categories_path="categories.json",
    custom_rules=None,
    use_llm=None,
    llm=None,
    llm_model=None,
    ollama_url=None,
):
    output = dict(pipeline_result)
    for key in ("valid_transactions", "duplicates"):
        if key in output and output[key] is not None:
            output[key] = categorize_transactions(
                output[key],
                categories_path=categories_path,
                custom_rules=custom_rules,
                use_llm=use_llm,
                llm=llm,
                llm_model=llm_model,
                ollama_url=ollama_url,
            )
    return output