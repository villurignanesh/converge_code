from dataclasses import dataclass
from typing import List, Tuple
import re

# Minimal command representation expected by tests
@dataclass
class Command:
    name: str
    args: Tuple = ()

# For compatibility; tests may import Action or Command
Action = Command

def expand_rp(commands: List[Command]) -> List[Command]:
    """
    Expand RP n t constructs in a simple way: when encountering Command('RP', (n,t)),
    it repeats the following n commands t times (in-place expansion). If n==0 or t==0, it's a no-op.
    This function returns a new list of commands expanded; nested RP not supported beyond single-level.
    """
    out: List[Command] = []
    i = 0
    while i < len(commands):
        cmd = commands[i]
        if cmd.name.upper() == 'RP':
            if len(cmd.args) != 2:
                i += 1
                continue
            n, t = cmd.args
            if n <= 0 or t <= 0:
                i += 1
                continue
            # collect next n commands
            following = []
            for j in range(i+1, min(i+1+n, len(commands))):
                following.append(commands[j])
            # expand
            for _ in range(t):
                out.extend(following)
            i += 1
        else:
            out.append(cmd)
            i += 1
    return out

class BrainProgram:
    """
    Minimal brain parser: reads lines, produces list of Command objects.
    Supports lines like:
      MOVE_F
      RP 2 3
      MOVE_R
    and comments (# ...)
    """
    def __init__(self, commands: List[Command]):
        self.commands = commands

    @classmethod
    def from_file(cls, path: str):
        cmds: List[Command] = []
        with open(path, 'r') as f:
            for raw in f:
                line = raw.strip()
                if not line or line.startswith('#'):
                    continue
                parts = re.split(r"\s+", line)
                name = parts[0].upper()
                args = tuple()
                if len(parts) > 1:
                    # parse numeric arguments if any
                    parsed = []
                    for p in parts[1:]:
                        try:
                            parsed.append(int(p))
                        except ValueError:
                            parsed.append(p)
                    args = tuple(parsed)
                cmds.append(Command(name, args))
        return cls(cmds)

    def expand(self):
        self.commands = expand_rp(self.commands)

    def __iter__(self):
        return iter(self.commands)

    def __len__(self):
        return len(self.commands)


# convenience: provide a small execute helper for simple runs (used by run module)
def execute(program: BrainProgram, executor_callable):
    """
    Execute a BrainProgram given an executor_callable(cmd: Command) -> None
    Executor should handle each Command name.
    """
    for c in program:
        executor_callable(c)
