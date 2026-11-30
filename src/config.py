from __future__ import annotations
import os

try:  # optional convenience
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

def env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}

def env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default

USE_LLM = env_bool("BUDGETPILOT_USE_LLM", default=False)
LLM_MODEL = os.getenv("BUDGETPILOT_LLM_MODEL", "llama3.2:latest")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_TIMEOUT = env_int("OLLAMA_TIMEOUT", 90)