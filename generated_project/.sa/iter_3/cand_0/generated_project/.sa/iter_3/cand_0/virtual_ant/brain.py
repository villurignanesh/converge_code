# compatibility shim: some tests import virtual_ant.brain
from michael_ant.brain import *

__all__ = getattr(__import__("michael_ant.brain", fromlist=["__all__"]), "__all__", ["Command", "Action", "expand_rp", "BrainProgram"])  # pragma: no cover
