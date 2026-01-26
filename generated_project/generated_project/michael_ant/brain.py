from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple


@dataclass(frozen=True)
class Command:
    op: str
    args: Tuple[int, ...] = ()
    raw: str = ""


def parse_brain_file(path: str) -> List[Command]:
    cmds: List[Command] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            raw = line.rstrip("\n")
            stripped = raw.strip()
            if not stripped or stripped.startswith("#"):
                continue
            parts = stripped.split()
            op = parts[0].upper()
            if op == "RP":
                if len(parts) != 3:
                    raise ValueError(f"RP requires 2 integers: {raw}")
                n = int(parts[1])
                t = int(parts[2])
                cmds.append(Command(op=op, args=(n, t), raw=stripped))
            else:
                if len(parts) != 1:
                    raise ValueError(f"Unexpected args for {op}: {raw}")
                cmds.append(Command(op=op, raw=stripped))
    return cmds


def expand_rp(commands: Sequence[Command]) -> List[Command]:
    """Expand RP n t into a flat list. Supports nesting deterministically.

    Semantics: RP n t repeats the *next n commands* (after RP) for t times.
    The repeated block is expanded after recursively expanding any RP inside it.

    If RP appears near end and fewer than n commands remain, repeats what exists.
    If n<=0 or t<=0 => no-op (RP removed).
    """

    def expand_from(i: int, seq: Sequence[Command]) -> Tuple[List[Command], int]:
        out: List[Command] = []
        idx = i
        while idx < len(seq):
            c = seq[idx]
            if c.op != "RP":
                out.append(c)
                idx += 1
                continue

            n, t = c.args
            idx += 1
            if n <= 0 or t <= 0:
                continue

            block = list(seq[idx : idx + n])
            idx = min(len(seq), idx + n)

            expanded_block = expand_rp(block)
            for _ in range(t):
                out.extend(expanded_block)

        return out, idx

    expanded, _ = expand_from(0, commands)
    return expanded
