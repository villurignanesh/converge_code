from dataclasses import dataclass
from typing import List, Optional


@dataclass
class Command:
    name: str
    args: List[str]

    def __repr__(self):
        if self.args:
            return f"Command({self.name!r}, {self.args!r})"
        return f"Command({self.name!r})"


def parse_brain_text(text: str) -> List[Command]:
    """Parse brain program text into a list of Command objects.

    The format is simple: one command per line, arguments separated by spaces.
    Blank lines and lines starting with # are ignored.
    """
    commands: List[Command] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#"):
            continue
        parts = line.split()
        name = parts[0].upper()
        args = parts[1:]
        commands.append(Command(name, args))
    return commands


def expand_rp(commands: List[Command]) -> List[Command]:
    """Expand RP n t constructs.

    RP n t repeats the next n commands t times. If there are not enough commands
    following RP, it repeats whatever is available. This function performs a single
    left-to-right expansion pass.
    """
    out: List[Command] = []
    i = 0
    while i < len(commands):
        cmd = commands[i]
        if cmd.name == "RP":
            # expect two args: n and t
            if len(cmd.args) >= 2:
                try:
                    n = int(cmd.args[0])
                    t = int(cmd.args[1])
                except ValueError:
                    # malformed RP, treat as noop
                    i += 1
                    continue
                # collect next n commands
                seq = []
                j = i + 1
                while j < len(commands) and len(seq) < n:
                    seq.append(commands[j])
                    j += 1
                # repeat t times
                for _ in range(max(t, 0)):
                    out.extend(seq)
                # skip the RP and the n commands we consumed
                i = j
                continue
            else:
                # malformed RP => ignore
                i += 1
                continue
        else:
            out.append(cmd)
            i += 1
    return out


# Backwards compatibility: expose names tests may import
Action = Command
BrainProgram = List[Command]


def load_brain_file(path: str) -> List[Command]:
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    return parse_brain_text(text)
