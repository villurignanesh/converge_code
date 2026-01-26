from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Sequence, Tuple

from virtual_ant.va import VirtualAnt


@dataclass(frozen=True)
class Action:
    name: str
    args: Tuple[int, ...] = ()


def parse_brain_file(path: str) -> List[Action]:
    actions: List[Action] = []
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            op = parts[0].upper()
            if op == "RP":
                if len(parts) != 3:
                    raise ValueError("RP requires exactly 2 integers: RP n t")
                n = int(parts[1])
                t = int(parts[2])
                actions.append(Action("RP", (n, t)))
            else:
                actions.append(Action(op, ()))
    return actions


def expand_rp(actions: Sequence[Action]) -> List[Action]:
    """Expand RP n t by repeating the next n actions t times.

    Nested RP is allowed (it will be expanded as encountered).
    """
    out: List[Action] = []
    i = 0
    while i < len(actions):
        a = actions[i]
        if a.name != "RP":
            out.append(a)
            i += 1
            continue
        n, t = a.args
        n = max(0, int(n))
        t = max(0, int(t))
        block = list(actions[i + 1 : i + 1 + n])
        # Expand block recursively first (so nested RP inside the block works)
        block_expanded = expand_rp(block) if block else []
        for _ in range(t):
            out.extend(block_expanded)
        i = i + 1 + n
    return out


def execute_actions(ant: VirtualAnt, actions: Iterable[Action]) -> List[str]:
    """Execute actions until exhausted or MAX_NUMBER_OF_STEPS reached.

    Returns the executed action names (log).
    """
    log: List[str] = []
    for a in actions:
        if ant.steps >= ant.max_steps:
            break
        if a.name == "RP":
            # RP should be expanded before execution; ignore if present.
            continue
        fn = getattr(ant, a.name, None)
        if fn is None:
            # Unknown action: ignore but do not crash; still counts as a step? Spec doesn't say.
            # We choose: do not count as a step.
            continue
        before = ant.steps
        fn()
        after = ant.steps
        if after > before:
            log.append(a.name)
    return log
