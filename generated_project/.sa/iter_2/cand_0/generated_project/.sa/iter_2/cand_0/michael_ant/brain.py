from enum import Enum
from typing import List, Tuple, Any, Iterable


class Command(Enum):
    MARK = "MARK"
    MOVE_F = "MOVE_F"
    MOVE_B = "MOVE_B"
    MOVE_L = "MOVE_L"
    MOVE_R = "MOVE_R"
    CWL = "CWL"
    CWR = "CWR"
    CWF = "CWF"
    CWB = "CWB"
    PUSH = "PUSH"
    POP = "POP"
    PEEK = "PEEK"
    CLEAR = "CLEAR"
    BJPI = "BJPI"
    CJPI = "CJPI"
    BACKTRACK = "BACKTRACK"
    RP = "RP"


def parse_brain_file(path: str) -> List[List[str]]:
    """Parse a brain text file into a list of token lists (one per logical command).

    Each non-empty, non-comment line becomes a list of whitespace-separated tokens.
    Lines starting with # are comments.
    """
    lines = []
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            tokens = line.split()
            lines.append(tokens)
    return lines


def expand_rp(program: Iterable[List[str]]) -> List[List[str]]:
    """Expand RP n t constructs in a program represented as a list of token-lists.

    Semantics: RP n t repeats the next n actions t times. The RP line itself is removed
    and replaced by the repeated actions.

    If n is larger than remaining commands, it repeats whatever follows until end.
    """
    prog = list(program)
    i = 0
    out: List[List[str]] = []
    while i < len(prog):
        tokens = prog[i]
        if len(tokens) >= 1 and tokens[0].upper() == Command.RP.value:
            # Expect RP n t
            if len(tokens) < 3:
                # malformed RP -> treat as no-op
                i += 1
                continue
            try:
                n = int(tokens[1])
                t = int(tokens[2])
            except ValueError:
                i += 1
                continue
            # collect next n commands
            seq = []
            j = i + 1
            while j < len(prog) and len(seq) < n:
                seq.append(prog[j])
                j += 1
            # replicate seq t times
            for _ in range(t):
                for s in seq:
                    out.append(list(s))
            # skip the RP and the n commands (we already added them)
            i = j
        else:
            out.append(list(tokens))
            i += 1
    return out


class BrainProgram:
    """Represents a brain program loaded from a text file or from tokens.

    - program: list of token-lists
    - expand(): returns an expanded list where RP constructs are expanded
    """

    def __init__(self, program: List[List[str]]):
        self.program = [list(p) for p in program]

    @classmethod
    def from_file(cls, path: str) -> "BrainProgram":
        return cls(parse_brain_file(path))

    def expand(self) -> List[List[str]]:
        return expand_rp(self.program)


# convenience: allow `from michael_ant.brain import expand_rp, Command`
__all__ = ["Command", "expand_rp", "BrainProgram", "parse_brain_file"]
