"""Optional local Ollama REST API integration (zero paid APIs, offline-capable)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

import requests


@dataclass
class OllamaStatus:
    """Connection status and locally installed models for Ollama."""

    available: bool
    base_url: str
    installed_models: list[str] = field(default_factory=list)
    error_message: str | None = None
    install_instructions: str = (
        "1. Install Ollama for free from https://ollama.com/download\n"
        "2. Start the Ollama service (runs at http://localhost:11434)\n"
        "3. Pull a lightweight open-source model when ready: `ollama pull llama3.2` or `ollama pull mistral`"
    )


class OllamaProvider:
    """Thin, safe client for local Ollama inference."""

    def __init__(
        self,
        base_url: str | None = None,
        timeout_seconds: int | None = None,
    ) -> None:
        self.base_url = (base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")).rstrip("/")
        self.timeout_seconds = int(timeout_seconds or os.getenv("OLLAMA_TIMEOUT_SECONDS", "45"))

    def check_availability(self) -> OllamaStatus:
        """Check whether local Ollama server is running and list installed models."""
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=3)
            resp.raise_for_status()
            payload = resp.json()
            models = [m.get("name") for m in payload.get("models", []) if m.get("name")]
            return OllamaStatus(
                available=True,
                base_url=self.base_url,
                installed_models=models,
            )
        except requests.exceptions.ConnectionError:
            return OllamaStatus(
                available=False,
                base_url=self.base_url,
                error_message=f"Local Ollama server not reachable at {self.base_url}. Using Python Reasoning Mode.",
            )
        except Exception as exc:
            return OllamaStatus(
                available=False,
                base_url=self.base_url,
                error_message=f"Ollama check failed ({exc}). Using Python Reasoning Mode.",
            )

    def generate_text(self, model: str, prompt: str, system_prompt: str = "") -> str:
        """Call local Ollama /api/generate with strict grounding instructions."""
        if not model:
            raise ValueError("No Ollama model selected.")

        full_prompt = (
            f"{system_prompt.strip()}\n\n"
            "STRICT GROUNDING RULE: Never invent, alter, or extrapolate numerical metrics. "
            "Use ONLY the exact numbers provided in the verified analytical facts below.\n\n"
            f"{prompt.strip()}"
        )

        resp = requests.post(
            f"{self.base_url}/api/generate",
            json={
                "model": model,
                "prompt": full_prompt,
                "stream": False,
                "options": {"temperature": 0.2, "num_predict": 450},
            },
            timeout=self.timeout_seconds,
        )
        resp.raise_for_status()
        data: dict[str, Any] = resp.json()
        return str(data.get("response", "")).strip()
