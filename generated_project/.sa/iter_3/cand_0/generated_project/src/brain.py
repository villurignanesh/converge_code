from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

from .va import VirtualAnt


@dataclass(frozen=True)
class Token:
    op: str
    args: Tuple[int, ...] = ()


SIMPLE_OPS = {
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
}


def parse_brain(path: str) -> List[Token]:
    tokens: List[Token] = []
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
                tokens.append(Token("RP", (n, t)))
            elif op in SIMPLE_OPS:
                if len(parts) != 1:
                    raise ValueError(f"{op} takes no arguments")
                tokens.append(Token(op))
            else:
                raise ValueError(f"Unknown operation: {op}")
    return tokens


def _expand_rp(tokens: Sequence[Token]) -> List[Token]:
    """Expand RP n t into repeated token sequences.

    Deterministic, supports nested RP by expanding recursively.
    If RP appears near end and fewer than n tokens follow, repeats what exists.
    """
    out: List[Token] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok.op != "RP":
            out.append(tok)
            i += 1
            continue

        n, t = tok.args
        n = max(0, n)
        t = max(0, t)
        block = list(tokens[i + 1 : i + 1 + n])
        # Recursively expand inside the block first
        block_expanded = _expand_rp(block) if block else []
        for _ in range(t):
            out.extend(block_expanded)
        i = i + 1 + n
    return out


def interpret(va: VirtualAnt, tokens: Sequence[Token]) -> List[str]:
    expanded = _expand_rp(tokens)
    log: List[str] = []

    for tok in expanded:
        if va.steps >= va.max_steps:
            break
        log.append(tok.op if tok.op != "RP" else f"RP {tok.args[0]} {tok.args[1]}")
        # Dispatch
        getattr(va, tok.op)()

    return log
