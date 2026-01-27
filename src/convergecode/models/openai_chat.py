from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any


def _request_timeout_seconds() -> int:
    return max(1, int(os.getenv("LLM_TIMEOUT_SECONDS", "300")))


def _extract_json_payload(raw_text: str) -> dict[str, Any]:
    raw_text = raw_text.strip()
    try:
        return json.loads(raw_text)
    except json.JSONDecodeError:
        start = raw_text.find("{")
        end = raw_text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise ValueError("Model response did not contain valid JSON.")
        return json.loads(raw_text[start : end + 1])


@dataclass
class OpenAIChatModel:
    """OpenAI-compatible chat-completions client via urllib (no external deps)."""

    model_name: str = "gpt-5.2"
    api_key: str | None = None
    base_url: str = "https://api.openai.com/v1"

    def __post_init__(self) -> None:
        self.api_key = self.api_key or os.getenv("OPENAI_API_KEY") or os.getenv("MSWEA_MODEL_API_KEY")
        if not self.api_key:
            raise RuntimeError("Missing API key (set OPENAI_API_KEY).")
        self.cost = 0.0
        self.n_calls = 0

    def query(self, messages: list[dict[str, str]], **kwargs) -> dict[str, str]:
        payload = {
            "model": self.model_name,
            "messages": messages,
        }
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url.rstrip('/')}/chat/completions",
            data=data,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=_request_timeout_seconds()) as resp:
                body = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="ignore")
            raise RuntimeError(f"Model request failed: {exc.code} {exc.reason} - {detail}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Model request failed: {exc}") from exc
        except TimeoutError as exc:
            raise RuntimeError(
                "Model request timed out. Increase LLM_TIMEOUT_SECONDS or retry the run."
            ) from exc

        response = json.loads(body)
        content = response["choices"][0]["message"]["content"]
        self.n_calls += 1
        return {"role": "assistant", "content": content}


__all__ = ["OpenAIChatModel", "_extract_json_payload"]

