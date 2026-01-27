from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional


@dataclass(frozen=True)
class Action:
    op: str
    n: Optional[int] = None
    t: Optional[int] = None


VALID_OPS = {
    "MARK",
    "MOVE_F",
    "MOVE_B",
    "MOVE_L",
    "MOVE_R",
    "CWL",
    "CWR",
    "CWF",
    "CWB",
    "PUSH",
    "POP",
    "PEEK",
    "CLEAR",
    "BJPI",
    "CJPI",
    "BACKTRACK",
    "RP",
}


def parse_brain(path: str) -> List[Action]:
    """Parses a brain file.

    Format: one action per line, optional comments starting with '#'.
    RP n t is written as: RP 3 10
    """
    actions: List[Action] = []
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            parts = line.split()
            op = parts[0].upper()
            if op not in VALID_OPS:
                raise ValueError(f"Unknown action: {op}")
            if op == "RP":
                if len(parts) != 3:
                    raise ValueError("RP requires exactly two integers: RP n t")
                n = int(parts[1])
                t = int(parts[2])
                actions.append(Action(op=op, n=n, t=t))
            else:
                if len(parts) != 1:
                    raise ValueError(f"Action {op} takes no arguments")
                actions.append(Action(op=op))
    return actions
