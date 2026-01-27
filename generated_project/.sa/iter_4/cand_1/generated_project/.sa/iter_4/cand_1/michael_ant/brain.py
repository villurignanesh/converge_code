from dataclasses import dataclass
from typing import List, Iterable

@dataclass
class Command:
    """A simple representation of an action/command.

    name: uppercase string (e.g. 'MOVE_F', 'RP')
    args: list of string arguments (if any)
    """
    name: str
    args: List[str]

    def __repr__(self) -> str:
        if self.args:
            return f"Command({self.name} {' '.join(self.args)})"
        return f"Command({self.name})"


def parse_lines(lines: Iterable[str]) -> List[Command]:
    """Parse lines of a brain file into a list of Command objects.

    Lines starting with '#' or empty lines are ignored.
    Each non-empty line is split on whitespace; first token is command name.
    """
    commands: List[Command] = []
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        if line.startswith('#'):
            continue
        parts = line.split()
        name = parts[0].upper()
        args = parts[1:]
        commands.append(Command(name, args))
    return commands


def expand_rp(commands: List[Command]) -> List[Command]:
    """Expand RP n t directives.

    Semantics implemented:
      - When encountering RP n t, look at the next n commands (if available);
        append those n commands repeated t times into the result, and skip the
        original n commands (so the RP replaces the original following chunk).
      - If parsing of n or t fails, RP is treated as a no-op.
      - If there are fewer than n following commands, use whatever is available.
    """
    res: List[Command] = []
    i = 0
    while i < len(commands):
        cmd = commands[i]
        if cmd.name == "RP":
            # expect two args: n and t
            if len(cmd.args) < 2:
                i += 1
                continue
            try:
                n = int(cmd.args[0])
                t = int(cmd.args[1])
            except Exception:
                i += 1
                continue
            start = i + 1
            end = min(start + max(0, n), len(commands))
            chunk = commands[start:end]
            for _ in range(max(0, t)):
                for c in chunk:
                    # append shallow copy
                    res.append(Command(c.name, list(c.args)))
            # skip RP and the chunk
            i = end
        else:
            res.append(Command(cmd.name, list(cmd.args)))
            i += 1
    return res


class BrainProgram:
    """Simple container for a list of commands.

    Usage:
      BrainProgram.from_file(path) -> BrainProgram
      program.expanded() -> list of Command (with RP expanded)
    """
    def __init__(self, commands: List[Command]):
        self.commands = list(commands)

    @classmethod
    def from_file(cls, path: str) -> "BrainProgram":
        with open(path, "r", encoding="utf-8") as f:
            cmds = parse_lines(f)
        return cls(cmds)

    def expanded(self) -> List[Command]:
        return expand_rp(self.commands)

    def __iter__(self):
        return iter(self.commands)


def execute(program: BrainProgram, va=None, logger=None):
    """Basic executor stub: iterates commands and optionally calls methods on 'va'.

    This is intentionally minimal: it tries to call a method or attribute on the
    provided va object matching the command name (lowercased), passing args.
    It's provided so tests that import execute can call it; complex behavior is
    out of scope for this minimal implementation.
    """
    for cmd in program.commands:
        name = cmd.name.lower()
        # try method on va
        if va is not None and hasattr(va, name):
            method = getattr(va, name)
            try:
                method(*cmd.args)
            except TypeError:
                # ignore mismatched args in this minimal executor
                try:
                    method()
                except Exception:
                    pass
        else:
            # just log/ignore unknown commands
            if logger:
                logger.write(f"IGNORED {cmd}\n")
    return True
