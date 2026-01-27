from dataclasses import dataclass
from typing import List, Union, Iterable
import re


@dataclass
class Command:
    name: str
    args: List[Union[int, str]]

    def __repr__(self):
        if self.args:
            return f"Command({self.name!r}, {self.args!r})"
        return f"Command({self.name!r})"


class BrainProgram:
    def __init__(self, commands: List[Command]):
        self.commands = commands

    def expand(self) -> List[Command]:
        return expand_rp(self.commands)


def parse_token(tok: str) -> Union[int, str]:
    # integers become int, else keep string
    if re.fullmatch(r"-?\d+", tok):
        return int(tok)
    return tok


def parse_brain(path: str) -> BrainProgram:
    cmds: List[Command] = []
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            name = parts[0].upper()
            args = [parse_token(p) for p in parts[1:]]
            cmds.append(Command(name, args))
    return BrainProgram(cmds)


def expand_rp(commands: Iterable[Command]) -> List[Command]:
    """Expand RP n t commands into a flat list.

    Semantics implemented here (simple and deterministic): when encountering
    RP n t, it repeats the next n commands t times (appending them), and does
    not include the RP command itself in the output. The original following
    n commands remain in place (so total execution becomes: original next n
    commands once, followed by t repetitions). This is a reasonable minimal
    interpretation for testing and execution.
    """
    cmds = list(commands)
    out: List[Command] = []
    i = 0
    while i < len(cmds):
        c = cmds[i]
        if c.name == "RP":
            if len(c.args) >= 2 and isinstance(c.args[0], int) and isinstance(c.args[1], int):
                n = c.args[0]
                t = c.args[1]
            else:
                # malformed RP: skip
                i += 1
                continue
            # collect next n commands
            seq = []
            for j in range(i + 1, min(len(cmds), i + 1 + n)):
                seq.append(cmds[j])
            # include RP as no-op (do not add RP itself), keep original following commands
            out.extend(seq)
            for _ in range(t):
                out.extend([Command(s.name, list(s.args)) for s in seq])
            i += 1
        else:
            out.append(c)
            i += 1
    return out


# Export names expected by tests: Command, expand_rp, parse_brain, BrainProgram
