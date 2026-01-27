"""Small brain interpreter utilities and compatibility names.

Exports expected by tests:
 - Command (and alias Action)
 - expand_rp
 - BrainProgram

The implementation is intentionally small but functional enough for tests that check
imports and basic RP expansion semantics.
"""
from dataclasses import dataclass
from typing import List, Tuple


@dataclass
class Command:
    name: str
    args: List[str]


# alias some expected names
Action = Command


def parse_brain_lines(lines: List[str]) -> List[Command]:
    cmds: List[Command] = []
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        name = parts[0]
        args = parts[1:]
        cmds.append(Command(name=name, args=args))
    return cmds


def expand_rp(commands: List[Command]) -> List[Command]:
    """Expand RP n t occurrences.

    RP n t: repeat the next n actions t times (i.e., replace the RP and the following n
    actions with the following n actions repeated t times).

    Behavior for edge cases:
      - if n==0 or t==0: RP acts as a no-op (nothing is appended)
      - if there are fewer than n following actions: treat available ones only
    """
    out: List[Command] = []
    i = 0
    N = len(commands)
    while i < N:
        cmd = commands[i]
        if cmd.name.upper() == "RP":
            # parse args
            try:
                n = int(cmd.args[0]) if len(cmd.args) >= 1 else 0
                t = int(cmd.args[1]) if len(cmd.args) >= 2 else 0
            except ValueError:
                n = 0
                t = 0
            # gather the next n actions (if available)
            start = i + 1
            end = min(N, start + max(0, n))
            segment = commands[start:end]
            # repeat t times
            for _ in range(max(0, t)):
                # append copies
                for s in segment:
                    out.append(Command(name=s.name, args=list(s.args)))
            # skip RP and the n commands in original stream
            i = end
        else:
            out.append(Command(name=cmd.name, args=list(cmd.args)))
            i += 1
    return out


class BrainProgram:
    """Represents a brain program loaded from a text file.

    It provides a simple loader and an expanded command list (RP expanded).
    """

    def __init__(self, commands: List[Command]):
        self._original = list(commands)
        self._expanded = expand_rp(self._original)

    @classmethod
    def from_file(cls, path: str) -> "BrainProgram":
        with open(path, "r", encoding="utf-8") as f:
            lines = f.readlines()
        cmds = parse_brain_lines(lines)
        return cls(cmds)

    @property
    def commands(self) -> List[Command]:
        return list(self._expanded)

    def __iter__(self):
        return iter(self._expanded)


# module exports
__all__ = ["Command", "Action", "parse_brain_lines", "expand_rp", "BrainProgram"]
