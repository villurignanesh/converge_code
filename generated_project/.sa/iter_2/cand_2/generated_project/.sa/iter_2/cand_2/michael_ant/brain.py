from dataclasses import dataclass
from typing import List, Iterable

@dataclass
class Command:
    name: str
    args: List[str]


def parse_brain(fp) -> List[Command]:
    """Parse a brain file-like object (or path string) into a list of Commands.

    Lines starting with # or empty lines are ignored. Each non-empty line is
    split by whitespace; the first token is the command name, the rest are args.
    """
    lines = []
    if isinstance(fp, str):
        with open(fp, 'r') as f:
            lines = f.readlines()
    else:
        lines = fp.readlines()
    cmds: List[Command] = []
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith('#'):
            continue
        parts = line.split()
        cmds.append(Command(name=parts[0].upper(), args=parts[1:]))
    return cmds


class BrainProgram:
    def __init__(self, commands: List[Command]):
        self.commands = list(commands)

    @classmethod
    def from_file(cls, path: str):
        return cls(parse_brain(path))

    def expand(self) -> List[Command]:
        return expand_rp(self.commands)


def expand_rp(commands: Iterable[Command]) -> List[Command]:
    """Expand RP n t constructs: when encountering RP n t, repeat the next n commands t times.

    This is a simple non-recursive expander. If RP references more commands than available,
    it repeats the available commands.
    """
    out: List[Command] = []
    cmds = list(commands)
    i = 0
    while i < len(cmds):
        cmd = cmds[i]
        if cmd.name == 'RP':
            # RP n t -> repeat next n commands t times
            if len(cmd.args) >= 2:
                try:
                    n = int(cmd.args[0])
                    t = int(cmd.args[1])
                except ValueError:
                    n = 0
                    t = 0
            else:
                n = 0
                t = 0
            # get the next n commands (if any)
            seq_start = i + 1
            seq_end = min(seq_start + n, len(cmds))
            seq = cmds[seq_start:seq_end]
            for _ in range(max(0, t)):
                out.extend(seq)
            # skip over the RP and the n commands
            i = seq_end
        else:
            out.append(cmd)
            i += 1
    return out


def execute(commands: Iterable[Command], ant, max_steps: int = 10000):
    """Execute a sequence of Command on an ant object.

    The ant is expected to provide methods matching command names (e.g., MOVE_F, PUSH).
    This executor stops if max_steps is reached.
    """
    cmds = list(commands)
    steps = 0
    for c in cmds:
        if steps >= max_steps:
            break
        name = c.name
        # Map command names to ant methods where possible
        method = getattr(ant, name, None)
        if callable(method):
            # call without args; if args exist, try to pass first arg as integer
            if c.args:
                try:
                    method(*[int(a) for a in c.args])
                except Exception:
                    # fallback to calling without args
                    method()
            else:
                method()
        else:
            # Unknown command: ignore (could be extended)
            pass
        steps = ant.steps if hasattr(ant, 'steps') else steps + 1
    return ant
