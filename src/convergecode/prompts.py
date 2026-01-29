from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from jinja2 import Environment


@lru_cache(maxsize=1)
def _load_prompts() -> dict[str, Any]:
    path = Path(__file__).parent / "config" / "prompts.json"
    return json.loads(path.read_text(encoding="utf-8"))


def get_prompt_template(section: str, key: str) -> str:
    prompts = _load_prompts()
    template = prompts.get(section, {}).get(key)
    if not template:
        raise KeyError(f"Missing prompt template: {section}.{key}")
    return str(template)


def render_prompt(section: str, key: str, **context: Any) -> str:
    prompts = _load_prompts()
    template = prompts.get(section, {}).get(key)
    if not template:
        raise KeyError(f"Missing prompt template: {section}.{key}")
    env = Environment(autoescape=False, trim_blocks=True, lstrip_blocks=True)
    env.filters["tojson"] = lambda value: json.dumps(value, ensure_ascii=False)
    return env.from_string(template).render(**context)


__all__ = ["get_prompt_template", "render_prompt"]
