# Compatibility shim: some test suites import virtual_ant.brain
from michael_ant.brain import *

__all__ = [
    "Command",
    "expand_rp",
    "parse_brain",
    "BrainProgram",
]
