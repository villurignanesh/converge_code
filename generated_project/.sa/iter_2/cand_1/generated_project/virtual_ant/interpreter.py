from __future__ import annotations

from dataclasses import dataclass

from .brain import Action
from .constants import MAX_NUMBER_OF_STEPS
from .va_adt import VirtualAnt


@dataclass
class ExecResult:
    steps: int
    executed: list[str]


class BrainInterpreter:
    def __init__(self, ant: VirtualAnt):
        self.ant = ant
        self.steps = 0
        self.log: list[str] = []

    def _do_action(self, act: Action) -> None:
        # Each action counts as 1 step.
        if self.steps >= MAX_NUMBER_OF_STEPS:
            return

        name = act.name
        if name == "RP":
            raise RuntimeError("Internal error: RP should be expanded by execute()")

        fn = getattr(self.ant, name, None)
        if fn is None or not callable(fn):
            raise ValueError(f"Unknown action: {name}")

        fn()
        self.steps += 1
        self.log.append(name)

    def execute(self, actions: list[Action]) -> ExecResult:
        i = 0
        while i < len(actions) and self.steps < MAX_NUMBER_OF_STEPS:
            act = actions[i]
            if act.name != "RP":
                self._do_action(act)
                i += 1
                continue

            n, t = act.args
            if n < 0 or t < 0:
                raise ValueError(f"RP n t must be non-negative: {act.raw}")
            if n == 0 or t == 0:
                i += 1
                continue

            block = actions[i + 1 : i + 1 + n]
            if len(block) < n:
                raise ValueError(f"RP requests {n} following actions, but file ended")
            if any(a.name == "RP" for a in block):
                raise ValueError("Nested RP is not supported (explicitly rejected)")

            # Execute block t times
            for _ in range(t):
                for b in block:
                    if self.steps >= MAX_NUMBER_OF_STEPS:
                        break
                    self._do_action(b)
                if self.steps >= MAX_NUMBER_OF_STEPS:
                    break

            i += 1 + n

        return ExecResult(steps=self.steps, executed=self.log)
