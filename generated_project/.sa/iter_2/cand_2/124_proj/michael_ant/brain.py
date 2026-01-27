from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple


@dataclass(frozen=True)
class Instruction:
    op: str
    args: Tuple[int, ...] = ()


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


def parse_brain_file(path: str) -> List[Instruction]:
    """Parse a brain file.

    Syntax:
      - One instruction per line.
      - Comments start with '#'.
      - RP n t is supported.
    """
    program: List[Instruction] = []
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            op = parts[0].upper()
            if op not in VALID_OPS:
                raise ValueError(f"Unknown instruction: {op}")
            if op == "RP":
                if len(parts) != 3:
                    raise ValueError("RP requires exactly 2 integers: RP n t")
                n = int(parts[1])
                t = int(parts[2])
                if n < 0 or t < 0:
                    raise ValueError("RP n and t must be non-negative")
                program.append(Instruction(op=op, args=(n, t)))
            else:
                if len(parts) != 1:
                    raise ValueError(f"{op} takes no arguments")
                program.append(Instruction(op=op))
    return program
