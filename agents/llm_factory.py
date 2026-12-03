"""LLM factory and Ollama connectivity health checks."""

from typing import Any
import httpx
from langchain_ollama import ChatOllama

from config import OLLAMA_BASE_URL, OLLAMA_MODEL, OLLAMA_TEMPERATURE
from utils.logger import get_logger

logger = get_logger(__name__)


def get_llm(
    model: str = OLLAMA_MODEL,
    temperature: float = OLLAMA_TEMPERATURE,
    base_url: str = OLLAMA_BASE_URL,
    num_ctx: int = 4096,
) -> ChatOllama:
    """Create a configured ChatOllama instance with adequate context window."""
    return ChatOllama(
        model=model,
        temperature=temperature,
        base_url=base_url,
        num_ctx=num_ctx,
    )


def check_ollama_health(
    base_url: str = OLLAMA_BASE_URL,
    model: str = OLLAMA_MODEL,
    timeout_s: float = 3.0,
) -> dict[str, Any]:
    """Check whether Ollama is reachable and the configured model is available."""
    try:
        resp = httpx.get(f"{base_url.rstrip('/')}/api/tags", timeout=timeout_s)
        resp.raise_for_status()
        payload = resp.json()
        available_models = [m.get("name", "") for m in payload.get("models", [])]
        model_ready = any(
            m == model or m.startswith(f"{model}:") for m in available_models
        )
        return {
            "reachable": True,
            "model_ready": model_ready,
            "configured_model": model,
            "available_models": available_models,
            "error": None,
        }
    except Exception as exc:
        logger.warning("Ollama health check failed at %s: %s", base_url, exc)
        return {
            "reachable": False,
            "model_ready": False,
            "configured_model": model,
            "available_models": [],
            "error": str(exc),
        }
