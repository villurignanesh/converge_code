from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple


@dataclass(frozen=True)
class Action:
    name: str
    args: Tuple[int, ...] = ()


def parse_brain(path: str) -> List[Action]:
    """Parse a brain file.

    Format:
      - One action per line
      - Comments start with '#'
      - RP n t is written as: RP <n> <t>
    """

    actions: List[Action] = []
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            name = parts[0].upper()
            if name == "RP":
                if len(parts) != 3:
                    raise ValueError("RP requires two integers: RP n t")
                n = int(parts[1])
                t = int(parts[2])
                actions.append(Action("RP", (n, t)))
            else:
                actions.append(Action(name, ()))
    return actions
