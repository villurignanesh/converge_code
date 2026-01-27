from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Tuple


@dataclass(frozen=True)
class Instruction:
    op: str
    args: Tuple[int, ...] = ()


Action = Instruction


def parse_brain_file(path: str) -> List[Action]:
    """Parses actions, one per line.

    Supported:
      MARK, MOVE_F, MOVE_B, MOVE_L, MOVE_R,
      CWL, CWR, CWF, CWB,
      PUSH, POP, PEEK, CLEAR,
      BJPI, CJPI,
      BACKTRACK,
      RP n t

    Lines may include comments starting with '#'.
    """
    actions: List[Action] = []
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            parts = line.split()
            op = parts[0].upper()
            if op == "RP":
                if len(parts) != 3:
                    raise ValueError(f"RP requires 2 integers: {raw.strip()}")
                n = int(parts[1])
                t = int(parts[2])
                actions.append(Instruction(op="RP", args=(n, t)))
            else:
                if len(parts) != 1:
                    raise ValueError(f"Unexpected args for {op}: {raw.strip()}")
                actions.append(Instruction(op=op))
    return actions


def parse_brain(path: str) -> List[Action]:
    return parse_brain_file(path)


def expand_rp(actions: Iterable[Action]) -> List[Action]:
    flat: List[Action] = []
    items = list(actions)
    i = 0
    while i < len(items):
        inst = items[i]
        if inst.op != "RP":
            flat.append(inst)
            i += 1
            continue
        n, t = inst.args
        n = max(0, int(n))
        t = max(0, int(t))
        block = items[i + 1 : i + 1 + n]
        expanded = expand_rp(block) if block else []
        for _ in range(t):
            flat.extend(expanded)
        i = i + 1 + n
    return flat


@dataclass
class BrainProgram:
    program: List[Instruction]

    def execute(self, ant: object) -> List[str]:
        executed: List[str] = []
        for inst in expand_rp(self.program):
            fn = getattr(ant, inst.op, None)
            if callable(fn):
                fn()
            if hasattr(ant, "steps"):
                ant.steps = int(getattr(ant, "steps")) + 1
            executed.append(inst.op)
        return executed
