# Top-level compatibility shim expected by some tests
from michael_ant.stack import *

# Expose Position, Stack, StackOverflowError, StackUnderflowError
__all__ = [
    "Position",
    "Stack",
    "StackOverflowError",
    "StackUnderflowError",
]
