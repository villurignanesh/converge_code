import os
from typing import List, Union, Sequence, Optional

__all__ = ["Command", "parse_brain", "expand_rp", "BrainProgram", "execute"]


class Command:
    """Represents an atomic command/action in the brain program.

    Attributes:
      - name: str (e.g., 'MOVE_F', 'RP')
      - args: list of arguments (strings or ints)
    """

    def __init__(self, name: str, *args: Union[str, int]):
        self.name = str(name).upper()
        # normalize numeric args to int when possible
        parsed_args = []
        for a in args:
            if isinstance(a, str):
                # try to parse integer
                try:
                    parsed_args.append(int(a))
                except Exception:
                    parsed_args.append(a)
            else:
                parsed_args.append(a)
        self.args = parsed_args

    def __repr__(self) -> str:
        return f"Command({self.name!r}, {', '.join(map(repr, self.args))})"

    def copy(self) -> "Command":
        return Command(self.name, *list(self.args))


def parse_brain(source: Union[str, Sequence[str]]) -> List[Command]:
    """Parse a brain description.

    Accepts either a path to a file (string) or an iterable of lines (list of str).
    Lines starting with '#' or empty lines are ignored. Tokens are split by whitespace.
    """
    lines: List[str]
    if isinstance(source, str) and os.path.exists(source):
        with open(source, "r", encoding="utf-8") as f:
            lines = f.readlines()
    elif isinstance(source, str):
        # treat as raw text
        lines = source.splitlines()
    else:
        # assume iterable of lines
        lines = list(source)

    commands: List[Command] = []
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        name = parts[0]
        args = []
        for token in parts[1:]:
            # try to parse int
            try:
                args.append(int(token))
            except Exception:
                args.append(token)
        commands.append(Command(name, *args))
    return commands


def expand_rp(commands: List[Command]) -> List[Command]:
    """Expand RP n t commands.

    Semantics implemented:
      - When an RP n t is encountered, we append t repetitions of the next n commands
        to the expanded output. Execution then proceeds normally (the original next n
        commands will still appear when we reach them). This matches a common
        interpretation of repeating the following actions t times (in addition to their
        normal occurrence).

    The function does not try to recursively expand newly created RP expansions (it uses
    the original list to decide which commands to copy at each RP occurrence).
    """

    result: List[Command] = []
    i = 0
    L = len(commands)
    # Work on original list snapshot
    while i < L:
        cmd = commands[i]
        if cmd.name == "RP":
            # expect two arguments: n and t
            n = 0
            t = 0
            if len(cmd.args) >= 1 and isinstance(cmd.args[0], int):
                n = cmd.args[0]
            if len(cmd.args) >= 2 and isinstance(cmd.args[1], int):
                t = cmd.args[1]
            # slice next n commands from original list
            start = i + 1
            end = min(L, start + max(0, n))
            segment = commands[start:end]
            for _ in range(max(0, t)):
                # append copies so identity issues don't appear
                for s in segment:
                    result.append(s.copy())
            # move past the RP and continue; we do NOT skip the original segment here
            i += 1
            continue
        else:
            result.append(cmd.copy())
            i += 1
    return result


class BrainProgram:
    """Simple container for a brain program (list of Command objects)."""

    def __init__(self, commands: Optional[List[Command]] = None):
        self.commands = list(commands) if commands is not None else []

    @classmethod
    def from_file(cls, path: str) -> "BrainProgram":
        cmds = parse_brain(path)
        return cls(cmds)

    def expand(self) -> List[Command]:
        return expand_rp(self.commands)

    def __repr__(self) -> str:
        return f"BrainProgram({len(self.commands)} commands)"


def execute(program: Union[BrainProgram, List[Command], str], max_steps: Optional[int] = None) -> List[Command]:
    """A minimal executor that returns the sequence of commands that would be executed.

    This is intentionally lightweight: it expands RP constructs and returns the
    list of commands (as Command objects) up to max_steps if provided.
    """
    if isinstance(program, BrainProgram):
        cmds = program.expand()
    elif isinstance(program, list):
        cmds = expand_rp(program)
    elif isinstance(program, str):
        cmds = expand_rp(parse_brain(program))
    else:
        raise TypeError("Unsupported program type")

    if max_steps is not None:
        return cmds[: max_steps]
    return cmds
