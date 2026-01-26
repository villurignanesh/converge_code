from __future__ import annotations

from dataclasses import dataclass


@dataclass
class DeterministicModel:
    """Deterministic model for tests: returns pre-seeded outputs in order."""

    outputs: list[str]
    cost_per_call: float = 0.0

    def __post_init__(self) -> None:
        self.cost = 0.0
        self.n_calls = 0
        self._idx = 0

    def query(self, messages: list[dict[str, str]], **kwargs) -> dict[str, str]:
        _ = messages, kwargs
        if self._idx >= len(self.outputs):
            raise RuntimeError("DeterministicModel ran out of outputs.")
        content = self.outputs[self._idx]
        self._idx += 1
        self.n_calls += 1
        self.cost += self.cost_per_call
        return {"role": "assistant", "content": content}

